"""One-variant staged capacity sweep: video global 64, action global 32.

Each candidate runs in a fresh DDP process group with real optimizer updates.
No model/optimizer checkpoints are written. B/action defaults to full-focus ROI
stress, so a barely trained Query Head cannot give an optimistic capacity limit.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from gazewam import paths as P
from training.vpp2_adapt.distributed_utils import accumulation_steps
from training.vpp2_adapt.launch_distributed import resolve_gpus
from training.vpp2_adapt.probe_batch import Children, child_failure, choose_candidate
from training.vpp2_focus.run import write_json


def candidates(global_batch, world_size, requested=None):
    accumulation_steps(global_batch, 1, world_size)
    per_rank = global_batch // world_size
    if requested is None:
        return [m for m in range(1, per_rank + 1) if per_rank % m == 0]
    if not requested or min(requested) < 1:
        raise ValueError('Candidates must be positive')
    return sorted(set(requested))


def latest_video_checkpoint(variant):
    # Reuse the completed user smoke tests, never a partially written checkpoint
    # or an action checkpoint. Explicit --video-checkpoint overrides discovery.
    summaries = sorted(P.RESULTS_ROOT.glob(f'staged_check_{variant}_*/video/summary.json'),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    for path in summaries:
        result = json.loads(path.read_text())
        if result.get('status') == 'passed' and result.get('stage') == 'video':
            weights = Path(result['weights'])
            if weights.is_file(): return weights.resolve()
    raise ValueError('No completed video checkpoint found; pass --video-checkpoint explicitly')


def evaluate(summary, expected, memory_fraction, min_free_gib):
    if summary.get('status') != 'passed' or summary.get('mode') != 'capacity_only':
        raise ValueError('Missing successful capacity-only result')
    if summary.get('steps_this_run', 0) < 3:
        raise ValueError('Need at least three optimizer steps including initialized AdamW state')
    for key, value in expected.items():
        if summary['recipe'].get(key) != value:
            raise ValueError('Child recipe mismatch: ' + key)
    ranks = summary['rank_results']
    if len(ranks) != expected['world_size'] or {r['rank'] for r in ranks} != set(range(expected['world_size'])):
        raise ValueError('Missing rank memory/update reports')
    names = ['action_full'] if expected['stage'] == 'action' else (
        ['video_lora', 'roi_head'] if expected['variant'] == 'B' else ['video_lora'])
    updates = dict.fromkeys(names, summary['steps_this_run'])
    if any(r['optimizer_updates'] != updates for r in ranks):
        raise ValueError('Incomplete optimizer updates')
    if any(not math.isfinite(summary[k]) or summary[k] <= 0
           for k in ('samples_per_second', 'median_seconds_after_first')):
        raise ValueError('Invalid timing')
    for rank in ranks:
        for key in ('peak_allocated_gib', 'peak_reserved_gib', 'minimum_free_gib_after_step', 'total_gib'):
            if not math.isfinite(rank[key]) or rank[key] < 0:
                raise ValueError('Invalid memory measurement')
        if rank['total_gib'] <= 0: raise ValueError('Invalid GPU capacity')
    safe = all(r['peak_reserved_gib'] <= memory_fraction * r['total_gib'] and
               r['minimum_free_gib_after_step'] >= max(min_free_gib, (1 - memory_fraction) * r['total_gib'])
               for r in ranks)
    return dict(status='safe' if safe else 'insufficient_headroom',
                peak_allocated_gib=max(r['peak_allocated_gib'] for r in ranks),
                peak_reserved_gib=max(r['peak_reserved_gib'] for r in ranks),
                minimum_free_gib_after_step=min(r['minimum_free_gib_after_step'] for r in ranks),
                median_step_seconds=summary['median_seconds_after_first'],
                samples_per_second=summary['samples_per_second'],
                gpu_names=sorted({r['gpu'] for r in ranks}))


def command(args, stage, micro, output):
    global_batch = args.video_global_batch if stage == 'video' else args.action_global_batch
    cmd = [str(P.POLICY_PYTHON), '-m', 'training.vpp2_staged.launch', '--gpus', args.gpus,
           '--stage', stage, '--variant', args.variant, '--micro', str(micro),
           '--global-batch', str(global_batch), '--steps', str(args.steps),
           '--capacity-only', '--output', str(output)]
    if stage == 'action':
        cmd += ['--video-checkpoint', str(args.video_checkpoint)]
        if args.variant == 'B': cmd += ['--capacity-roi', args.action_roi]
    return cmd


class Runner:
    def __init__(self): self.process = None

    def stop(self):
        if self.process is not None: Children.kill(self.process)

    def execute(self, cmd, logfile, run_dir, timeout):
        with logfile.open('w') as log:
            self.process = subprocess.Popen(cmd, cwd=P.ROOT, env=dict(os.environ),
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            started = time.monotonic()
            try:
                while self.process.poll() is None:
                    # One rank can OOM while others wait inside NCCL. Stop the
                    # whole candidate promptly, then classify from rank failures.
                    if any(run_dir.glob('rank_*_failure.json')):
                        self.stop()
                        return self.process.returncode or 1
                    if time.monotonic() - started > timeout:
                        self.stop(); return 124
                    time.sleep(1)
                return self.process.returncode
            finally:
                self.stop(); self.process = None


def sweep(args, stage, out, runner):
    world = len(args.gpus.split(','))
    batch = args.video_global_batch if stage == 'video' else args.action_global_batch
    rows = []; fatal = False
    for micro in candidates(batch, world, args.candidates):
        try: accumulation = accumulation_steps(batch, micro, world)
        except ValueError:
            rows.append(dict(micro=micro, status='skipped_not_divisible'))
            continue
        candidate = out / stage / f'micro_{micro}'
        candidate.mkdir(parents=True)
        run_dir = candidate / 'run'
        cmd = command(args, stage, micro, run_dir)
        write_json(candidate / 'command.json', cmd)
        print(f'PROBE {stage} micro={micro} world_size={world} global_batch={batch} accumulation={accumulation}', flush=True)
        write_json(out / 'status.json', dict(status='running', stage=stage, micro=micro,
                                            log=str(candidate / 'launch.log')))
        began = time.monotonic()
        code = runner.execute(cmd, candidate / 'launch.log', run_dir, args.timeout)
        row = dict(micro=micro, accumulation=accumulation, global_batch=batch,
                   world_size=world, output=str(candidate), returncode=code,
                   wall_seconds=time.monotonic() - began)
        if code == 0:
            try:
                summary = json.loads((run_dir / 'summary.json').read_text())
                expected = dict(stage=stage, variant=args.variant, micro=micro,
                                world_size=world, global_batch=batch,
                                capacity_roi=args.action_roi if stage == 'action' and args.variant == 'B' else 'predicted')
                row.update(evaluate(summary, expected, args.memory_fraction, args.min_free_gib))
            except (OSError, KeyError, ValueError, TypeError) as error:
                row.update(status='failed', error=repr(error)); fatal = True
        else:
            status, failures = child_failure(run_dir, code)
            row.update(status=status, failures=failures)
            fatal = status != 'cuda_oom'
        rows.append(row)
        write_json(out / stage / 'progress.json', rows)
        print('CANDIDATE', json.dumps(row), flush=True)
        if code != 0 or fatal: break
    selected = None if fatal else choose_candidate(rows)
    result = dict(stage=stage, variant=args.variant, global_batch=batch, world_size=world,
                  status='passed' if selected else 'failed' if fatal else 'no_safe_candidate',
                  recommended_micro=selected['micro'] if selected else None,
                  recommended_accumulation=selected['accumulation'] if selected else None,
                  max_safe_micro=max((r['micro'] for r in rows if r['status'] == 'safe'), default=None),
                  largest_completed_micro=max((r['micro'] for r in rows if r['status'] in ('safe', 'insufficient_headroom')), default=None),
                  capacity_roi=args.action_roi if stage == 'action' and args.variant == 'B' else 'predicted',
                  candidates=rows)
    if selected:
        # Capacity stress never leaks into the normal training/probe command.
        verify = ['bash', str(P.ROOT / 'scripts/train_staged.sh'), '--gpus', args.gpus,
                  '--stage', stage, '--variant', args.variant, '--micro', str(selected['micro']),
                  '--global-batch', str(batch), '--steps', '2', '--probe',
                  '--output', str(out / stage / 'verify_recommended')]
        if stage == 'action': verify += ['--video-checkpoint', str(args.video_checkpoint)]
        result['verification_command'] = shlex.join(verify)
    (out / stage).mkdir(parents=True, exist_ok=True)
    write_json(out / stage / 'summary.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=('A', 'B'), required=True)
    p.add_argument('--gpus', required=True)
    p.add_argument('--stages', nargs='+', choices=('video', 'action'), default=['video', 'action'])
    p.add_argument('--video-global-batch', type=int, default=64)
    p.add_argument('--action-global-batch', type=int, default=32)
    p.add_argument('--video-checkpoint', type=Path)
    p.add_argument('--candidates', nargs='+', type=int)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--action-roi', choices=('full-focus', 'predicted'), default='full-focus')
    p.add_argument('--memory-fraction', type=float, default=.90)
    p.add_argument('--min-free-gib', type=float, default=8.)
    p.add_argument('--timeout', type=int, default=3600, help='Seconds per candidate, including model load')
    p.add_argument('--output', type=Path)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if not 3 <= args.steps <= 2000 or args.timeout <= 0: p.error('Require steps in 3..2000 and a positive timeout')
    if not 0 < args.memory_fraction < 1 or args.min_free_gib < 0: p.error('Invalid memory margin')
    if len(args.stages) != len(set(args.stages)): p.error('Duplicate stages')
    world = len(args.gpus.split(','))
    try:
        visible = resolve_gpus(args.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
        sets = {stage: candidates(args.video_global_batch if stage == 'video' else args.action_global_batch,
                                  world, args.candidates) for stage in args.stages}
        if 'action' in args.stages:
            args.video_checkpoint = (args.video_checkpoint or latest_video_checkpoint(args.variant)).resolve()
            if not args.video_checkpoint.is_file(): raise ValueError('Missing video checkpoint')
    except ValueError as error: p.error(str(error))
    out = (args.output or P.RESULTS_ROOT / ('staged_batch_' + args.variant + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))).resolve()
    plan = dict(variant=args.variant, gpus=args.gpus, cuda_visible_devices=visible, world_size=world,
                stages=args.stages, video_global_batch=args.video_global_batch, action_global_batch=args.action_global_batch,
                video_checkpoint=str(args.video_checkpoint) if args.video_checkpoint else None,
                candidates=sets, optimizer_steps=args.steps, memory_fraction=args.memory_fraction,
                min_free_gib=args.min_free_gib, action_roi=args.action_roi, output=str(out))
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run: return 0
    if out.exists() and any(out.iterdir()): p.error('Use a fresh output directory')
    out.mkdir(parents=True, exist_ok=True); write_json(out / 'plan.json', plan)
    runner = Runner(); results = {}
    def interrupted(signum, frame): raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        # Strictly serial: one variant and one candidate owns the chosen GPUs.
        for stage in args.stages:
            results[stage] = sweep(args, stage, out, runner)
            if results[stage]['status'] == 'failed': break
        passed = len(results) == len(args.stages) and all(r['status'] == 'passed' for r in results.values())
        status = 'passed' if passed else 'not_passed'
        summary = dict(status=status, plan=plan, stages=results,
                       note='Fastest safe tested candidate; throughput excludes step 1. B full-focus is conservative stress throughput, not predicted-ROI throughput.')
        write_json(out / 'summary.json', summary)
        write_json(out / 'status.json', dict(status=status))
        print('STAGED_BATCH_SUMMARY', out / 'summary.json', flush=True)
        for stage, result in results.items():
            print(stage, 'recommended_micro=', result['recommended_micro'], 'max_safe_micro=', result['max_safe_micro'],
                  'accumulation=', result['recommended_accumulation'], flush=True)
            if result.get('verification_command'): print(result['verification_command'], flush=True)
        return 0 if passed else 1
    except BaseException as error:
        write_json(out / 'status.json', dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error)))
        raise
    finally:
        runner.stop(); signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    raise SystemExit(main())
