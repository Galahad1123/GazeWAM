"""Persistent, detached single-variant H200 training pipelines.

This supervisor intentionally lives OUTSIDE vpp2_staged: adding launch helpers
must not change the trainer's implementation fingerprint or its resume format.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import traceback
import zipfile

from gazewam import paths as P
from training.vpp2_adapt.launch_distributed import resolve_gpus


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def profile(variant):
    world = 4 if variant == 'A' else 8
    common = dict(variant=variant, world_size=world, lr=1e-4, roi_lr=1e-4,
                  warmup=100, seed=42, save_every=100, capacity_roi='predicted')
    return dict(format='gazewam_staged_pipeline_v1', variant=variant, world_size=world,
                stages={
                    'video': dict(common, stage='video', micro=16 if variant == 'A' else 8,
                                  global_batch=64, steps=2000, schedule_steps=2000),
                    'action': dict(common, stage='action', micro=8 if variant == 'A' else 4,
                                   global_batch=32, steps=10000, schedule_steps=10000)})


def backend_fingerprints():
    files = list((P.ROOT / 'training/vpp2_staged').glob('*.py')) + [
        P.ROOT / 'training/vpp2_focus/ras.py', P.ROOT / 'training/vpp2_focus/roi_heads.py',
        P.ROOT / 'training/vpp2_focus/lora.py', P.ROOT / 'training/vpp2_adapt/core.py',
        P.ROOT / 'training/vpp2_adapt/distributed_utils.py']
    return {str(p.relative_to(P.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def checkpoint_exists(path):
    """Check an atomically published torch-save archive without loading 11 GiB.

The trainer still performs actual deserialization and strict recipe validation.
This rejects absent/truncated archives; it does not claim a full tensor checksum.
"""
    if not path.is_file() or not path.stat().st_size:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return any(n.endswith('/data.pkl') for n in archive.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def stage_state(out, stage, recipe):
    directory = out / stage
    target = recipe['steps']
    weights = directory / f'weights_{target:06d}.pt'
    if not directory.exists() or not any(directory.iterdir()):
        return dict(mode='new', resume=None, weights=str(weights))
    run_file = directory / 'run.json'
    if run_file.exists():
        run = read_json(run_file)
        expected = {k: v for k, v in recipe.items() if k not in ('steps', 'save_every')}
        differing = [k for k, v in expected.items() if run.get('recipe', {}).get(k) != v]
        if differing or run.get('capacity_only') or run.get('probe'):
            raise ValueError(f'{stage}: existing stage is not this production recipe: {differing}')
    summary_file = directory / 'summary.json'
    if summary_file.exists():
        summary = read_json(summary_file)
        if (summary.get('status') == 'passed' and summary.get('completed_steps') == target
                and summary.get('stage') == stage and summary.get('variant') == recipe['variant']
                and summary.get('mode') == 'train'):
            if not checkpoint_exists(weights):
                raise ValueError(f'{stage}: completed summary exists but final weights are missing/invalid: {weights}')
            return dict(mode='complete', resume=None, weights=str(weights))
    latest_file = directory / 'latest.json'
    if latest_file.exists():
        # latest.json is atomically written AFTER the full checkpoint. Covers
        # termination after the final save but before summary.json is published.
        latest = read_json(latest_file)
        if latest.get('step') == target and checkpoint_exists(weights) and checkpoint_exists(directory / 'resume.pt'):
            return dict(mode='complete_from_checkpoint', resume=None, weights=str(weights))
    # Final weights are atomically published after the final optimizer update
    # and parameter/synchronization checks. A kill while saving final optimizer
    # state must not resume at target (which the trainer correctly rejects).
    if run_file.exists() and checkpoint_exists(weights):
        return dict(mode='complete_from_weights', resume=None, weights=str(weights))
    for name in ('resume.pt', 'resume_previous.pt'):
        checkpoint = directory / name
        if checkpoint_exists(checkpoint):
            return dict(mode='resume', resume=str(checkpoint), weights=str(weights))
    # A kill before the first complete optimizer checkpoint cannot be resumed.
    # Preserve the attempt and let the trainer start with its required empty dir.
    return dict(mode='restart_without_checkpoint', resume=None, weights=str(weights))


def training_command(out, stage, recipe, gpus, resume=None):
    cmd = [str(P.POLICY_PYTHON), '-m', 'training.vpp2_staged.launch', '--gpus', gpus,
           '--stage', stage, '--variant', recipe['variant'], '--output', str(out / stage)]
    for key in ('micro', 'global_batch', 'steps', 'schedule_steps', 'lr', 'roi_lr', 'warmup', 'seed', 'save_every'):
        cmd += ['--' + key.replace('_', '-'), str(recipe[key])]
    if resume:
        cmd += ['--resume', str(resume)]
    elif stage == 'action':
        cmd += ['--video-checkpoint', str(out / 'video/weights_002000.pt')]
    # No --capacity-only / --capacity-roi: production B uses predicted ROI.
    return cmd


def acquire_lock(out):
    descriptor = os.open(out / '.pipeline.lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return descriptor


def validate_inherited_lock(out, descriptor):
    expected = (out / '.pipeline.lock').stat()
    actual = os.fstat(descriptor)
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError('Supervisor did not inherit the job lock')
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try: os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        process.wait()


def hardware_preflight(gpus, world):
    visible = resolve_gpus(gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
    code = '''import json, torch
expected = EXPECTED
assert torch.cuda.is_available(), 'CUDA is unavailable'
assert torch.cuda.device_count() == expected, 'Wrong visible GPU count'
rows=[]
for i in range(expected):
    with torch.cuda.device(i):
        prop=torch.cuda.get_device_properties(i)
        assert 'H200' in prop.name and prop.total_memory/2**30 >= 120, 'This preset expects full H200 GPUs'
        x=torch.ones((32,32),device='cuda',dtype=torch.bfloat16)
        assert torch.isfinite(x@x).all()
        torch.cuda.synchronize()
        free,total=torch.cuda.mem_get_info()
        rows.append(dict(index=i,name=prop.name,total_gib=total/2**30,free_gib=free/2**30))
print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,devices=rows)))
'''.replace('EXPECTED', str(world))
    result = subprocess.run([str(P.POLICY_PYTHON), '-c', code],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=visible),
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('H200 preflight failed:\n' + result.stdout + result.stderr)
    return json.loads(result.stdout), visible


def validate_manifest(out, settings):
    manifest = read_json(out / 'pipeline.json')
    if manifest.get('profile') != settings:
        raise ValueError('Output belongs to a different pipeline recipe; use its original script or a new --output')
    if manifest.get('backend_sha256') != backend_fingerprints():
        raise ValueError('Training code changed since this job started; restore the original code before resuming')
    return manifest


def run_pipeline(out, settings, gpus, session, lock_fd, command_builder=training_command):
    attempt = out / 'attempts' / session
    attempt.mkdir(parents=True, exist_ok=True)
    child = None
    current_stage = None
    interrupted_by = [None]
    def interrupted(signum, frame):
        interrupted_by[0] = signum
        raise KeyboardInterrupt(f'Pipeline interrupted by signal {signum}')
    handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    previous_hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    code = 0
    try:
        for stage in ('video', 'action'):
            current_stage = stage
            recipe = settings['stages'][stage]
            state = stage_state(out, stage, recipe)
            if state['mode'].startswith('complete'):
                print(f'{stage}: already complete; using {state["weights"]}', flush=True)
                continue
            if state['mode'] == 'restart_without_checkpoint':
                archive = out / 'abandoned' / f'{stage}_{session}'
                archive.parent.mkdir(parents=True, exist_ok=True)
                (out / stage).rename(archive)
                print(f'{stage}: no complete resume checkpoint; preserved prior attempt in {archive}', flush=True)
            cmd = command_builder(out, stage, recipe, gpus, state['resume'])
            write_json(attempt / f'{stage}.command.json', cmd)
            status = dict(status='running', variant=settings['variant'], stage=stage, session=session,
                          supervisor_pid=os.getpid(), mode=state['mode'], resume=state['resume'],
                          target_steps=recipe['steps'], log=str(out / f'{stage}.log'), updated=now())
            write_json(out / 'pipeline_status.json', status)
            print(f'{stage}: {shlex.join(cmd)}', flush=True)
            with (out / f'{stage}.log').open('a', buffering=1) as log:
                log.write(f'\n[{now()}] session={session} mode={state["mode"]}\n{shlex.join(cmd)}\n')
                child = subprocess.Popen(cmd, cwd=P.ROOT,
                    env=dict(os.environ, PYTHONUNBUFFERED='1'), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    pass_fds=(lock_fd,))
                # The launcher also holds the lock if only the supervisor dies.
                status.update(launcher_pid=child.pid, updated=now())
                write_json(out / 'pipeline_status.json', status)
                child_code = child.wait()
            child = None
            write_json(attempt / f'{stage}.exit.json', dict(exitcode=child_code, updated=now()))
            if child_code:
                code = child_code if child_code > 0 else 128 - child_code
                raise RuntimeError(f'{stage} exited {child_code}; see {out / (stage + ".log")}')
            if not stage_state(out, stage, recipe)['mode'].startswith('complete'):
                raise RuntimeError(f'{stage} exited 0 without a complete final checkpoint')
        status = dict(status='complete', variant=settings['variant'], session=session, updated=now(),
                      video_weights=str(out / 'video/weights_002000.pt'),
                      action_weights=str(out / 'action/weights_010000.pt'))
        print('STAGED_PIPELINE_COMPLETE', json.dumps(status), flush=True)
    except BaseException as error:
        code = 128 + (interrupted_by[0] or signal.SIGINT) if isinstance(error, KeyboardInterrupt) else code or 1
        status = dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      variant=settings['variant'], stage=current_stage, session=session,
                      exitcode=code, error=repr(error), updated=now())
        write_json(attempt / 'failure.json', dict(status, traceback=traceback.format_exc()))
        print('STAGED_PIPELINE_STOPPED', json.dumps(status), flush=True)
    finally:
        stop_process(child)
        for sig, handler in handlers.items(): signal.signal(sig, handler)
        signal.signal(signal.SIGHUP, previous_hup)
    write_json(out / 'pipeline_status.json', status)
    write_json(attempt / 'result.json', status)
    for path in (attempt / 'exitcode', out / 'pipeline.exitcode'):
        temp = path.with_suffix('.tmp'); temp.write_text(str(code) + '\n'); temp.replace(path)
    return code


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant', choices=('A', 'B'))
    p.add_argument('--output', type=Path, help='Persistent job directory; repeat this path after container restart')
    p.add_argument('--gpus', help='Relative visible GPU indices; defaults to 0..3 for A, 0..7 for B')
    p.add_argument('--dry-run', action='store_true', help='Print recipes and next commands without creating files or starting training')
    p.add_argument('--supervise', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    p.add_argument('--session', help=argparse.SUPPRESS)
    return p


def main():
    p = parser(); args = p.parse_args()
    settings = profile(args.variant)
    gpus = args.gpus or ','.join(map(str, range(settings['world_size'])))
    try:
        resolve_gpus(gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
        if len(gpus.split(',')) != settings['world_size']:
            raise ValueError(f'This preset needs exactly {settings["world_size"]} GPUs')
    except ValueError as error: p.error(str(error))
    out = (args.output or P.RESULTS_ROOT / f'train_staged_{args.variant}_H200_{settings["world_size"]}gpu').resolve()
    if args.supervise:
        if args.lock_fd is None or not args.session: p.error('Supervisor requires an inherited lock and session')
        try:
            validate_inherited_lock(out, args.lock_fd)
            validate_manifest(out, settings)
            return run_pipeline(out, settings, gpus, args.session, args.lock_fd)
        except Exception as error:
            status = dict(status='failed', variant=args.variant, session=args.session,
                          error=repr(error), updated=now(), exitcode=1)
            attempt = out / 'attempts' / args.session
            attempt.mkdir(parents=True, exist_ok=True)
            write_json(out / 'pipeline_status.json', status)
            write_json(attempt / 'failure.json', dict(status, traceback=traceback.format_exc()))
            (out / 'pipeline.exitcode').write_text('1\n')
            (attempt / 'exitcode').write_text('1\n')
            raise
        finally:
            if args.lock_fd is not None: os.close(args.lock_fd)
    if args.dry_run:
        if (out / 'pipeline.json').exists(): validate_manifest(out, settings)
        print(json.dumps(dict(output=str(out), profile=settings), indent=2))
        for stage, recipe in settings['stages'].items():
            state = stage_state(out, stage, recipe)
            print(stage, state['mode'], shlex.join(training_command(out, stage, recipe, gpus, state['resume'])))
        print('Dry run: no output directory created and no training started.')
        return 0
    out.mkdir(parents=True, exist_ok=True)
    lock_fd = acquire_lock(out)
    if lock_fd is None:
        print(f'Job already has a live supervisor/launcher; no duplicate started. Results: {out}')
        return 0
    try:
        if (out / 'pipeline.json').exists():
            validate_manifest(out, settings)
        else:
            if any(path.name != '.pipeline.lock' for path in out.iterdir()):
                raise ValueError('Existing output has no pipeline manifest; choose a new --output')
            write_json(out / 'pipeline.json', dict(profile=settings, backend_sha256=backend_fingerprints(),
                                                  created=now(), output=str(out)))
        states = {stage: stage_state(out, stage, recipe) for stage, recipe in settings['stages'].items()}
        if all(s['mode'].startswith('complete') for s in states.values()):
            print(f'Both stages are already complete. Results: {out}')
            return 0
        hardware, visible = hardware_preflight(gpus, settings['world_size'])
        session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + f'_{os.getpid()}'
        attempt = out / 'attempts' / session
        attempt.mkdir(parents=True)
        write_json(attempt / 'hardware.json', dict(hardware, cuda_visible_devices=visible))
        write_json(out / 'pipeline_status.json', dict(status='starting', variant=args.variant,
                   session=session, updated=now(), stage_states=states))
        (out / 'pipeline.exitcode').unlink(missing_ok=True)
        cmd = [str(P.POLICY_PYTHON), '-m', 'training.staged_jobs', args.variant, '--supervise',
               '--output', str(out), '--gpus', gpus, '--lock-fd', str(lock_fd), '--session', session]
        with (out / 'pipeline.log').open('a', buffering=1) as log:
            child = subprocess.Popen(cmd, cwd=P.ROOT, env=dict(os.environ, PYTHONUNBUFFERED='1'),
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=(lock_fd,))
        (out / 'pipeline.pid').write_text(str(child.pid) + '\n')
        print(f'{args.variant} submitted in background: supervisor PID={child.pid}, GPUs={gpus}')
        print('Results:', out)
        print('Follow logs:', shlex.join(['tail', '-n', '30', '-F', str(out / 'pipeline.log'),
                                         str(out / 'video.log'), str(out / 'action.log')]))
        print('After container restart, repeat the same command and output path to resume.')
        print('Submission is not training success; inspect pipeline_status.json and pipeline.exitcode.')
        return 0
    except Exception as error:
        write_json(out / 'submission_failure.json', dict(error=repr(error), updated=now()))
        raise
    finally:
        # Closing (not LOCK_UN) leaves the inherited open-file lock held by child.
        os.close(lock_fd)


if __name__ == '__main__':
    raise SystemExit(main())
