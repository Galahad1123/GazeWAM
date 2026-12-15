"""Sequential multi-GPU smoke test for ONE variant, including both stage resumes."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess

from gazewam import paths as P


def commands(args, out):
    common = ['bash', str(P.ROOT / 'scripts/train_staged.sh'), '--gpus', args.gpus,
              '--variant', args.variant, '--global-batch', str(args.global_batch),
              '--schedule-steps', '2000', '--warmup', '100', '--probe']
    plans = []
    last = args.steps if args.skip_resume else args.steps + 1
    for stage in ('video', 'action'):
        base = common + ['--stage', stage, '--output', str(out / stage)]
        if stage == 'action':
            base += ['--video-checkpoint', str(out / 'video' / f'weights_{last:06d}.pt')]
        plans.append((stage + '_initial', base + ['--steps', str(args.steps)]))
        if not args.skip_resume:
            # Resume is self-contained; the original video checkpoint is optional.
            resume_base = common + ['--stage', stage, '--output', str(out / stage)]
            plans.append((stage + '_resume', resume_base + ['--steps', str(last),
                         '--resume', str(out / stage / 'resume.pt')]))
    return plans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=('A', 'B'), default='B')
    p.add_argument('--gpus', default='0,1,2,3')
    p.add_argument('--global-batch', type=int, default=16)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--output', type=Path)
    p.add_argument('--skip-resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    from training.vpp2_adapt.launch_distributed import resolve_gpus
    from training.vpp2_adapt.distributed_utils import accumulation_steps
    try:
        visible = resolve_gpus(args.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
        accumulation_steps(args.global_batch, 1, len(args.gpus.split(',')))
    except ValueError as error: p.error(str(error))
    if not 2 <= args.steps <= 1999: p.error('--steps must be in 2..1999')
    out = args.output or P.RESULTS_ROOT / ('staged_check_' + args.variant + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out = out.resolve()
    plan = commands(args, out)
    if args.dry_run:
        for label, command in plan: print(label + ': ' + shlex.join(command))
        return
    if out.exists() and any(out.iterdir()): p.error('Choose an empty check output directory')
    out.mkdir(parents=True, exist_ok=True)
    print('OUTPUT', out, flush=True)
    from training.vpp2_focus.run import write_json
    write_json(out / 'plan.json', dict(variant=args.variant, gpus=args.gpus, commands=plan))
    # Test the selected devices in a separate process before loading any 14B model.
    preflight = '''import json, torch
expected = EXPECTED
assert torch.cuda.is_available() and torch.cuda.device_count() == expected
devices=[]
for i in range(expected):
    with torch.cuda.device(i):
        x=torch.ones((32,32),device='cuda',dtype=torch.bfloat16)
        assert torch.isfinite(x@x).all()
        torch.cuda.synchronize()
        devices.append(dict(index=i,name=torch.cuda.get_device_name(i),total_gib=torch.cuda.get_device_properties(i).total_memory/2**30))
print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,devices=devices)))
'''.replace('EXPECTED', str(len(args.gpus.split(','))))
    try:
        result = subprocess.run([str(P.POLICY_PYTHON), '-c', preflight], env=dict(os.environ, CUDA_VISIBLE_DEVICES=visible),
                                capture_output=True, text=True)
        (out / 'preflight.log').write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError('GPU preflight failed; see preflight.log: ' + result.stderr[-3000:])
        (out / 'hardware.json').write_text(result.stdout)
        print(result.stdout, flush=True)
        for label, command in plan:
            write_json(out / 'status.json', dict(status='running', phase=label))
            print(label + ': ' + shlex.join(command), flush=True)
            with (out / (label + '.log')).open('w') as log:
                process = subprocess.Popen(command, cwd=P.ROOT, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:
                    log.write(line); log.flush(); print(line, end='', flush=True)
                code = process.wait()
                if code: raise RuntimeError(f'{label} exited {code}; see {out / (label + ".log")}')
            stage = label.split('_')[0]
            summary = json.loads((out / stage / 'summary.json').read_text())
            if summary['status'] != 'passed' or not summary['probe']:
                raise RuntimeError(f'{label}: missing passed probe summary')
            write_json(out / (label + '_summary.json'), summary)
        write_json(out / 'status.json', dict(status='passed', variant=args.variant,
                   stages=['video', 'action'], resume_checked=not args.skip_resume))
        print('STAGED_CHECK_PASSED', out, flush=True)
    except Exception as error:
        write_json(out / 'status.json', dict(status='failed', error=repr(error)))
        raise


if __name__ == '__main__':
    main()
