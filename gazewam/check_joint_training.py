"""Check installed resources and run real Video LoRA + full Action DiT updates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from . import paths as P
from .download import digest


def audit_trainability(model, video_parameters, action_parameters):
    """Reject partial Action training, unfrozen video backbone, or omitted parameters."""
    video = dict(model.video_expert.named_parameters())
    lora = {id(p) for n, p in video.items() if 'lora_' in n}
    if not lora or any(p.requires_grad != ('lora_' in n) for n, p in video.items()):
        raise ValueError('Video DiT must train all and only its LoRA parameters')
    action = list(model.action_expert.parameters())
    proprio = list(model.proprio_encoder.parameters())
    if not action or not proprio or not all(p.requires_grad for p in action + proprio):
        raise ValueError('Every Action DiT and proprio parameter must be trainable')
    for label, parameters, expected in (
        ('video', video_parameters, lora),
        ('action', action_parameters, {id(p) for p in action + proprio}),
    ):
        actual = [id(p) for p in parameters]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError(f'{label} optimizer parameter coverage is incomplete or duplicated')
    import torch
    if any(p.dtype != torch.float32 for p in video_parameters + action_parameters):
        raise ValueError('Trainable master parameters must remain FP32')
    allowed = lora | {id(p) for p in action + proprio}
    if {id(p) for p in model.parameters() if p.requires_grad} != allowed:
        raise ValueError('Unexpected trainable parameters outside Video LoRA/Action/proprio')
    return dict(video_lora_parameters=sum(p.numel() for p in video_parameters),
                action_dit_parameters=sum(p.numel() for p in action),
                proprio_parameters=sum(p.numel() for p in proprio),
                frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                video_backbone_frozen=True, action_dit_fully_trainable=True,
                optimizer_parameter_coverage='100%', trainable_dtype='float32')


def check_dataset(full_hash):
    ready = json.loads((P.FOCUS_DATASET/'READY.json').read_text())
    rows = [json.loads(line) for line in (P.FOCUS_DATASET/'episodes.jsonl').read_text().splitlines() if line.strip()]
    if (ready.get('status') != 'ready' or not ready.get('loader_and_vae_checks_passed')
            or len(rows) != 500 or len({r['path'] for r in rows}) != 500
            or sum(r['frames'] for r in rows) != 138090):
        raise ValueError('Full validated 500-episode / 138090-frame dataset required')
    def verify(row):
        path = P.FOCUS_DATASET/row['path']
        if path.stat().st_size != row['bytes']:
            raise ValueError('Dataset shard size mismatch: '+str(path))
        if full_hash and digest(path) != row['sha256']:
            raise ValueError('Dataset shard SHA256 mismatch: '+str(path))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify, rows))
    import torch
    from training.vpp2_focus.dataset import FocusVideoDataset
    ds = FocusVideoDataset(P.FOCUS_DATASET, split='all', eligible_only=False)
    seen = set()
    for i, row in enumerate(ds.episodes):
        if row['task_id'] in seen:
            continue
        sample = ds[ds.offsets[i]]
        for key in ('video', 'action', 'proprio', 'context'):
            if not torch.isfinite(sample[key]).all():
                raise ValueError(f'Nonfinite {key} in task {row["task_id"]}')
        seen.add(row['task_id'])
    if seen != set(range(10)):
        raise ValueError('Missing task/text cache')
    return dict(episodes=len(rows), frames=138090, decoded_task_samples=len(seen),
                shard_validation='sha256' if full_hash else 'size', text_caches_loaded=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('A', 'B'), default='A',
                        help='A: primary camera; B: primary + focus supervision (both train full Action DiT)')
    parser.add_argument('--micro', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--steps', type=int, default=2, help='At least two optimizer steps; effective batch stays 16')
    parser.add_argument('--output', type=Path, help='New/empty result directory; defaults under GAZEWAM_RESULTS')
    parser.add_argument('--verify-resources', action='store_true', help='Also hash all weights, assets and 500 HDF5 shards (~69 GiB read)')
    parser.add_argument('--preflight-only', action='store_true', help='Check resources/CUDA/EGL without claiming training passed')
    args = parser.parse_args()
    if args.steps < 2:
        parser.error('--steps must be at least 2 to test initialized optimizer states')
    out = (args.output or P.RESULTS_ROOT/('joint_training_check_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('Use an empty output directory; previous results will not be overwritten')
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', training_passed=False, stage='preflight', variant=args.variant,
                  micro=args.micro, effective_batch=16, requested_steps=args.steps,
                  output=str(out), allocator=os.environ.get('PYTORCH_ALLOC_CONF', os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'default')),
                  scope='Video DiT LoRA + full Action DiT and proprio; original GPU FP32 AdamW states; no offload/quantization')
    def save():
        report['updated_at'] = datetime.now(timezone.utc).isoformat()
        temp = out/'report.tmp'
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        temp.replace(out/'report.json')
    save()
    print('OUTPUT', out, flush=True)
    log = (out/'check.log').open('w', buffering=1)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    class Tee:
        def __init__(self, original): self.original = original
        def write(self, value): self.original.write(value); log.write(value)
        def flush(self): self.original.flush(); log.flush()
        def isatty(self): return False
    sys.stdout, sys.stderr = Tee(old_stdout), Tee(old_stderr)
    original_build = original_step = run = torch = None
    try:
        for python in (P.POLICY_PYTHON, P.SIM_PYTHON):
            subprocess.run([str(python), '-m', 'pip', 'check'], check=True, stdout=log, stderr=subprocess.STDOUT)
        command = [str(P.ROOT/'scripts/gazewam'), 'doctor']
        if args.verify_resources: command.append('--verify-assets')
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        pin = json.loads((P.ROOT/'manifests/vpp2_weights.json').read_text())
        for item in pin['files']:
            path = P.VPP2_WEIGHTS/Path(item['path']).relative_to('checkpoints')
            if path.stat().st_size != item['size']:
                raise ValueError('Weight size mismatch: '+str(path))
        report['dataset'] = check_dataset(args.verify_resources)
        report['environment_passed'] = True
        report['resource_hashes_checked'] = args.verify_resources
        save()
        if args.preflight_only:
            report.update(status='preflight_passed', stage='complete')
            save()
            print('PREFLIGHT_PASSED (training not run)', flush=True)
            return 0
        import torch
        from training.vpp2_adapt import run
        report['gpu'] = dict(name=torch.cuda.get_device_name(), total_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                             torch=torch.__version__, cuda=torch.version.cuda)
        report['stage'] = 'model_load'
        save()
        original_build, original_step = run.build, torch.optim.AdamW.step
        expected_groups = {}
        def checked_build():
            result = original_build()
            model, video, vp, ap, cfg = result
            report['trainability'] = audit_trainability(model, vp, ap)
            if any(p.device.type != 'cuda' for p in vp + ap):
                raise ValueError('This check requires original CUDA training; CPU offload is not enabled')
            expected_groups['video_lora'] = {id(p) for p in vp}
            expected_groups['action_full'] = {id(p) for p in ap}
            report.update(stage='forward_backward', optimizer_updates=dict(video_lora=0, action_full=0))
            save()
            print('TRAINABILITY', json.dumps(report['trainability']), flush=True)
            return result
        def checked_step(optimizer, *step_args, **step_kwargs):
            ids = [id(p) for group in optimizer.param_groups for p in group['params']]
            kind = next((name for name, expected in expected_groups.items() if set(ids) == expected and len(ids) == len(expected)), None)
            if kind is None:
                raise ValueError('Actual optimizer does not cover the complete audited parameter group')
            report['stage'] = 'optimizer_step_'+kind
            save()
            result = original_step(optimizer, *step_args, **step_kwargs)
            report['optimizer_updates'][kind] += 1
            report['stage'] = 'forward_backward_or_checkpoint'
            save()
            return result
        run.build, torch.optim.AdamW.step = checked_build, checked_step
        original_argv = sys.argv
        sys.argv = ['joint-training-probe', '--variant', args.variant, '--micro', str(args.micro),
                    '--steps', str(args.steps), '--probe', '--output', str(out/'training')]
        try:
            run.main()
        finally:
            sys.argv = original_argv
        summary = json.loads((out/'training/summary.json').read_text())
        if (not summary['checks_passed'] or summary['completed_steps'] != args.steps
                or any(n != args.steps for n in report['optimizer_updates'].values())):
            raise RuntimeError('Joint optimizer updates did not complete')
        report.update(status='passed', training_passed=True, stage='complete', training_summary=summary)
        save()
        print('JOINT_TRAINING_PASSED', flush=True)
        return 0
    except Exception as error:
        oom = torch is not None and isinstance(error, torch.cuda.OutOfMemoryError)
        report.update(status='cuda_oom' if oom else 'failed', error=repr(error), traceback=traceback.format_exc())
        if torch is not None and torch.cuda.is_initialized():
            report['memory'] = dict(allocated_gib=torch.cuda.memory_allocated()/2**30,
                                   reserved_gib=torch.cuda.memory_reserved()/2**30,
                                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        save()
        traceback.print_exc()
        print('JOINT_TRAINING_NOT_PASSED', report['status'], 'report:', out/'report.json', flush=True)
        return 2 if oom else 1
    finally:
        if original_build is not None: run.build = original_build
        if original_step is not None: torch.optim.AdamW.step = original_step
        sys.stdout, sys.stderr = old_stdout, old_stderr
        log.close()


if __name__ == '__main__':
    raise SystemExit(main())
