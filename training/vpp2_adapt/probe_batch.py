"""Measure real joint-training capacity/throughput in fresh child processes.

Default: global batch 16 and 3 full optimizer steps per candidate. A/B parallel
mode assigns one GPU to each variant; DDP mode assigns all selected GPUs to one
variant at a time. The probe never changes loss routing or optimizer precision.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
from gazewam import paths as P
from training.vpp2_focus.run import write_json
from .distributed_utils import accumulation_steps
from .launch_distributed import resolve_gpus


def evaluate_candidate(summary, fraction, min_free_gib):
    if (summary.get('status') != 'passed' or summary.get('mode') != 'capacity_only'
            or summary.get('steps_this_run', 0) < 2):
        raise ValueError('Child did not complete a valid capacity test')
    ranks = summary['rank_results']
    world_size = summary['recipe']['world_size']
    if len(ranks) != world_size or {r['rank'] for r in ranks} != set(range(world_size)):
        raise ValueError('Incomplete rank reports')
    if any(r['optimizer_updates'] != dict(video_lora=summary['steps_this_run'], action_full=summary['steps_this_run']) for r in ranks):
        raise ValueError('Both optimizers must update on every rank')
    if any(not math.isfinite(summary[k]) or summary[k] <= 0 for k in ('samples_per_second', 'median_seconds_after_first')):
        raise ValueError('Invalid throughput measurement')
    safe = all(r['peak_reserved_gib'] <= fraction*r['total_gib'] and
               r['minimum_free_gib'] >= max(min_free_gib, (1-fraction)*r['total_gib']) for r in ranks)
    return dict(status='safe' if safe else 'insufficient_headroom',
                peak_reserved_gib=max(r['peak_reserved_gib'] for r in ranks),
                minimum_free_gib=min(r['minimum_free_gib'] for r in ranks),
                samples_per_second=summary['samples_per_second'],
                median_step_seconds=summary['median_seconds_after_first'])


def choose_candidate(rows):
    safe = [r for r in rows if r['status'] == 'safe']
    # A tie favors the smaller microbatch, retaining more memory margin.
    return max(safe, key=lambda r: (r['samples_per_second'], -r['micro'])) if safe else None


def child_failure(directory, returncode):
    failures = [json.loads(p.read_text()) for p in directory.glob('rank_*_failure.json')]
    if any(f.get('status') == 'cuda_oom' for f in failures): return 'cuda_oom', failures
    # No text matching: killed processes, missing data and NCCL errors are not assumed to be OOM.
    return 'failed', failures or [dict(error=f'Child exit {returncode}; see launch.log')]


class Children:
    def __init__(self):
        self.lock = threading.Lock(); self.processes = set(); self.stopped = threading.Event()

    def execute(self, command, logfile, timeout):
        with logfile.open('w') as handle:
            with self.lock:
                if self.stopped.is_set(): return -signal.SIGTERM
                process = subprocess.Popen(command, cwd=P.ROOT, env=dict(os.environ), stdout=handle,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                self.processes.add(process)
            try:
                try: return process.wait(timeout=timeout or None)
                except subprocess.TimeoutExpired:
                    self.kill(process)
                    return 124
            finally:
                with self.lock: self.processes.discard(process)

    @staticmethod
    def kill(process):
        if process.poll() is not None: return
        try: os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError: return
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try: os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            process.wait()

    def stop(self):
        self.stopped.set()
        with self.lock: active = list(self.processes)
        for process in active: self.kill(process)


def probe_variant(args, variant, gpus, output, children):
    output.mkdir(parents=True)
    world_size = len(gpus.split(',')); rows = []; fatal = False
    for micro in sorted(set(args.candidates)):
        if children.stopped.is_set(): break
        try: accumulation = accumulation_steps(args.global_batch, micro, world_size)
        except ValueError:
            rows.append(dict(micro=micro, status='skipped_not_divisible')); continue
        directory = output/f'micro_{micro}'; directory.mkdir()
        run_dir = directory/'run'
        cmd = [str(P.POLICY_PYTHON), '-m', 'training.vpp2_adapt.launch_distributed', '--gpus', gpus,
               '--variant', variant, '--micro', str(micro), '--global-batch', str(args.global_batch),
               '--steps', str(args.steps), '--capacity-only', '--output', str(run_dir)]
        write_json(directory/'command.json', cmd)
        print(f'PROBE {variant} gpus={gpus} micro={micro} accumulation={accumulation}', flush=True)
        started = time.monotonic()
        code = children.execute(cmd, directory/'launch.log', args.timeout)
        row = dict(micro=micro, world_size=world_size, accumulation=accumulation,
                   global_batch=args.global_batch, wall_seconds=time.monotonic()-started,
                   output=str(directory), returncode=code)
        if code == 0:
            try:
                summary = json.loads((run_dir/'summary.json').read_text())
                if (summary['recipe']['world_size'] != world_size or summary['recipe']['micro'] != micro
                        or summary['recipe']['global_batch'] != args.global_batch or summary['variant'] != variant):
                    raise ValueError('Child batch geometry or variant differs from request')
                row.update(evaluate_candidate(summary, args.memory_fraction, args.min_free_gib))
            except (OSError, KeyError, ValueError) as error:
                row.update(status='failed', error=repr(error)); fatal = True
        else:
            status, failures = child_failure(run_dir, code)
            row.update(status=status, failures=failures)
            fatal = status != 'cuda_oom'
        rows.append(row)
        write_json(output/'progress.json', rows)
        print('PROBE_RESULT', variant, json.dumps(row), flush=True)
        # Larger microbatches are not tried after an actual OOM. Other errors stop
        # this variant too, but invalidate its recommendation rather than hiding it.
        if code != 0 or fatal: break
    recommended = None if fatal or children.stopped.is_set() else choose_candidate(rows)
    result = dict(variant=variant, gpus=gpus, world_size=world_size, global_batch=args.global_batch,
                  status='passed' if recommended else 'failed' if fatal else 'no_safe_candidate',
                  recommended_micro=recommended['micro'] if recommended else None,
                  max_safe_micro=max((r['micro'] for r in rows if r['status']=='safe'), default=None),
                  candidates=rows)
    if recommended:
        result['recommended_accumulation'] = recommended['accumulation']
        result['recommended_samples_per_second'] = recommended['samples_per_second']
        result['verification_command'] = shlex.join([str(P.ROOT/'scripts/train_distributed.sh'), '--gpus', gpus,
            '--variant', variant, '--micro', str(recommended['micro']), '--global-batch', str(args.global_batch),
            '--steps', '2', '--probe', '--output', str(output/'verify_recommended')])
    write_json(output/'summary.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus', default='0')
    p.add_argument('--variants', nargs='+', choices=('A', 'B'), default=['A', 'B'])
    p.add_argument('--parallel-variants', action='store_true', help='Exactly one selected GPU per variant; for parallel A/B runs')
    p.add_argument('--candidates', nargs='+', type=int, default=[1, 2, 4, 8, 16])
    p.add_argument('--global-batch', type=int, default=16)
    p.add_argument('--steps', type=int, default=3, help='At least two; step 1 excluded from steady throughput')
    p.add_argument('--memory-fraction', type=float, default=.85)
    p.add_argument('--min-free-gib', type=float, default=8.)
    p.add_argument('--timeout', type=int, default=0, help='Per candidate seconds including model load; 0 disables timeout')
    p.add_argument('--output', type=Path)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.steps < 2 or args.steps > 2000 or min(args.candidates) < 1 or args.global_batch < 1 or args.timeout < 0:
        p.error('Require steps in [2,2000], positive candidates/global batch and nonnegative timeout')
    if not 0 < args.memory_fraction < 1 or args.min_free_gib < 0: p.error('Invalid memory margin')
    if len(set(args.variants)) != len(args.variants): p.error('Duplicate variants')
    try: resolve_gpus(args.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
    except ValueError as error: p.error(str(error))
    gpu_ids = args.gpus.split(',')
    if args.parallel_variants and len(gpu_ids) != len(args.variants):
        p.error('--parallel-variants requires exactly one GPU per variant')
    assignments = dict(zip(args.variants, gpu_ids)) if args.parallel_variants else {v: args.gpus for v in args.variants}
    out = (args.output or P.RESULTS_ROOT/('batch_probe_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))).resolve()
    plan = dict(assignments=assignments, candidates=args.candidates, global_batch=args.global_batch,
                optimizer_steps=args.steps, memory_fraction=args.memory_fraction, min_free_gib=args.min_free_gib,
                output=str(out), recommendation='fastest measured safe candidate; confirm with full probe before long training')
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run: return 0
    if out.exists() and any(out.iterdir()): p.error('Use an empty output directory')
    out.mkdir(parents=True, exist_ok=True); write_json(out/'plan.json', plan)
    children = Children(); results = {}
    executor = ThreadPoolExecutor(max_workers=len(assignments) if args.parallel_variants else 1)
    try:
        futures = {executor.submit(probe_variant, args, v, gpus, out/v, children): v for v, gpus in assignments.items()}
        for future in as_completed(futures): results[futures[future]] = future.result()
    finally:
        children.stop(); executor.shutdown(wait=True, cancel_futures=True)
    success = all(r['status']=='passed' for r in results.values()) and len(results)==len(assignments)
    summary = dict(status='passed' if success else 'not_passed', plan=plan, variants=results,
                   note='Capacity probes include real Video LoRA and full Action AdamW updates, but skip checkpoint/inference. Recommendations apply only to the tested GPU allocation.')
    write_json(out/'summary.json', summary)
    print('BATCH_PROBE_SUMMARY', str(out/'summary.json'), flush=True)
    for v, result in results.items():
        print(v, 'recommended_micro=', result['recommended_micro'], 'max_safe_micro=', result['max_safe_micro'], flush=True)
        if 'verification_command' in result: print(result['verification_command'], flush=True)
    return 0 if success else 1


if __name__ == '__main__': raise SystemExit(main())
