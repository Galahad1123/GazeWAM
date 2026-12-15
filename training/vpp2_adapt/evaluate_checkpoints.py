"""Detached two-GPU checkpoint queue; the existing LIBERO episode protocol is unchanged."""
import argparse
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from gazewam import paths as P
from training.vpp2_adapt.launch_distributed import resolve_gpus


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def load_result(directory, variant, step, episodes):
    directory = Path(directory)
    summary = read(directory / 'adapt_summary.json')
    manifest = read(directory / 'manifest.json')
    rows = [read(p) for p in sorted(directory.glob('task*_episode*.json'))]
    indexed = {(r['task_id'], r['episode']): r for r in rows}
    expected = {(t, e) for t in range(10) for e in range(episodes)}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise ValueError(f'Incomplete or duplicate episodes: {directory}')
    if summary['smoke'] or summary['episodes'] != len(expected) or summary['episodes_per_task'] != episodes:
        raise ValueError(f'Wrong evaluation size/mode: {directory}')
    if summary['metadata']['variant'] != variant or summary['metadata']['step'] != step:
        raise ValueError(f'Wrong checkpoint identity: {directory}')
    if manifest['server'] != summary['metadata'] or manifest['episodes'] != episodes or manifest['smoke_chunks'] is not None:
        raise ValueError(f'Manifest/summary mismatch: {directory}')
    if manifest['protocol']['max_control_steps'] != 700:
        raise ValueError('This queue preserves the 700-step protocol')
    for (t, e), r in indexed.items():
        if r['mode'] != 'evaluation' or r['wrist_mode'] != 'black' or r['seed'] != 42 + t * 50 + e:
            raise ValueError(f'Wrong episode protocol: {directory}, {t}:{e}')
        if not 1 <= r['steps'] <= 700 or not all(math.isfinite(x) for k in ('infer_seconds', 'policy_seconds') for x in r[k]):
            raise ValueError(f'Invalid episode metrics: {directory}, {t}:{e}')
    successes = sum(r['success'] for r in rows)
    if summary['successes'] != successes or not math.isclose(summary['success_rate'], successes / len(rows)):
        raise ValueError(f'Incorrect aggregate: {directory}')
    return dict(summary=summary, manifest=manifest, rows=indexed)


def paired(left, right):
    """Compare right against left on exactly the same episode identities."""
    if left['manifest']['protocol'] != right['manifest']['protocol'] or left['manifest']['tasks'] != right['manifest']['tasks']:
        raise ValueError('Evaluation protocols differ')
    if left['rows'].keys() != right['rows'].keys():
        raise ValueError('Episode sets differ')
    counts = dict(both_success=0, left_only=0, right_only=0, both_failure=0)
    for key, a in left['rows'].items():
        b = right['rows'][key]
        if any(a[k] != b[k] for k in ('seed', 'init_sha256', 'wrist_mode', 'mode')):
            raise ValueError(f'Episode identity mismatch: {key}')
        label = 'both_success' if a['success'] and b['success'] else 'left_only' if a['success'] else 'right_only' if b['success'] else 'both_failure'
        counts[label] += 1
    discordant = counts['left_only'] + counts['right_only']
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(counts['left_only'], counts['right_only']) + 1)) / 2**discordant)
    return dict(**counts, matched_initial_states_and_seeds=True,
                delta_right_minus_left=(counts['right_only'] - counts['left_only']) / len(left['rows']),
                mcnemar_exact_two_sided_p=p)


def stopping_decision(results):
    """Conservative, predeclared rule; two A/B endpoint tests use alpha=.025 each."""
    if not all(s in results for s in (1400, 1700, 1900)):
        return dict(skip_1000=False, reason='Need both completed earlier stages and the 1900 reference')
    evidence = {}
    for v in 'AB':
        scores = [results[s][v]['summary']['success_rate'] for s in (1400, 1700, 1900)]
        comparison = paired(results[1400][v], results[1900][v])
        qualifies = scores[0] <= scores[1] <= scores[2] and comparison['delta_right_minus_left'] >= .05 and comparison['mcnemar_exact_two_sided_p'] <= .025
        evidence[v] = dict(scores_1400_1700_1900=scores, comparison_1400_to_1900=comparison, qualifies=qualifies)
    skip = all(e['qualifies'] for e in evidence.values())
    return dict(skip_1000=skip, evidence=evidence,
                reason='Both variants improve monotonically; endpoint gains >=5pp and paired p<=.025 each' if skip else 'Trend is not sufficiently clear in both variants; retain 1000')


def analysis(root, results):
    comparisons = {}
    for step in sorted(results):
        stage = results[step]
        comparisons[str(step)] = dict(
            A_vs_B=paired(stage['A'], stage['B']),
            versus_1900={v: paired(results[1900][v], stage[v]) for v in 'AB'},
            successes={v: stage[v]['summary']['successes'] for v in 'AB'},
            rates={v: stage[v]['summary']['success_rate'] for v in 'AB'})
    decision = stopping_decision(results)
    write(root / 'trend.json', dict(updated=time.time(), checkpoints=comparisons, decision=decision))
    lines = ['# Checkpoint comparison', '', 'Same official initial states and seeds; 20 episodes/task, 200/model; 700 control steps.',
             '', '| Step | A | B | B minus A |', '|---|---:|---:|---:|']
    for step, r in comparisons.items():
        lines.append(f"| {step} | {r['successes']['A']}/200 ({r['rates']['A']:.1%}) | {r['successes']['B']}/200 ({r['rates']['B']:.1%}) | {100*r['A_vs_B']['delta_right_minus_left']:+.1f} pp |")
    lines += ['', 'Decision: ' + decision['reason'], '', 'This is a checkpoint-screening rule for one training seed, not proof of convergence. Full paired counts and exact p-values: trend.json.']
    (root / 'trend.md').write_text('\n'.join(lines) + '\n')
    return decision


def free_ports():
    sockets = [socket.socket(), socket.socket()]
    try:
        for s in sockets:
            s.bind(('127.0.0.1', 0))
        return [s.getsockname()[1] for s in sockets]
    finally:
        for s in sockets:
            s.close()


def terminate(jobs):
    for p in jobs.values():
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    for p in jobs.values():
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def run_stage(root, plan, step):
    stage = root / f'step_{step:06d}'
    stage.mkdir(exist_ok=True)
    jobs, logs, ports = {}, [], free_ports()
    try:
        for i, v in enumerate('AB'):
            dest = stage / f'closed_loop_{v}'
            if (dest / 'adapt_summary.json').exists():
                load_result(dest, v, step, plan['episodes'])
                continue
            cmd = [str(P.POLICY_PYTHON), '-m', 'training.vpp2_adapt.evaluate', '--weights',
                   str(Path(plan['train_root']) / v / f'weights_{step:06d}.pt'), '--output', str(dest),
                   '--episodes', str(plan['episodes']), '--port', str(ports[i]), '--no-pair-summary']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan['devices'][i], MUJOCO_EGL_DEVICE_ID=plan['devices'][i], PYTHONUNBUFFERED='1')
            log = (stage / f'{v}.launch.log').open('a'); logs.append(log)
            jobs[v] = subprocess.Popen(cmd, cwd=P.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        write(stage / 'launch.json', dict(step=step, devices=plan['devices'], ports=ports, pids={v: p.pid for v, p in jobs.items()}, started=time.time()))
        while True:
            states = {}
            for v in 'AB':
                f = stage / f'closed_loop_{v}' / 'progress.json'
                states[v] = read(f) if f.exists() else dict(status='starting', completed=0, total=200)
            write(root / 'progress.json', dict(status='running', current_step=step, updated=time.time(), variants=states))
            failed = {v: p.returncode for v, p in jobs.items() if p.poll() not in (None, 0)}
            if failed:
                raise RuntimeError(f'Step {step} failed: {failed}; see {stage}/*launch.log')
            if all(p.poll() == 0 for p in jobs.values()):
                break
            time.sleep(10)
    finally:
        terminate(jobs)
        for log in logs:
            log.close()
    result = {v: load_result(stage / f'closed_loop_{v}', v, step, plan['episodes']) for v in 'AB'}
    paired(result['A'], result['B'])
    # Only the queue writes the paired summary, avoiding concurrent temporary-file races.
    from training.vpp2_adapt.summarize import summarize
    summarize(stage)
    return result


def run(root):
    root = root.resolve()
    with (root / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(root / 'plan.json')
        print(json.dumps(dict(queue_started=time.time(), pid=os.getpid(), output=str(root), steps=plan['steps'])), flush=True)
        results = {1900: {v: load_result(Path(plan['reference']) / f'closed_loop_{v}', v, 1900, plan['episodes']) for v in 'AB'}}
        completed, skipped, code = [], [], 1
        try:
            for step in plan['steps']:
                control = read(root / 'control.json')
                if control.get('stop_after_current_stage'):
                    stopped = dict(status='stopped_between_stages', completed=completed, pending=[s for s in plan['steps'] if s not in completed + skipped], updated=time.time())
                    write(root / 'status.json', stopped)
                    write(root / 'progress.json', stopped)
                    code = 0
                    return
                if step in control.get('skip_steps', []) or (step == 1000 and stopping_decision(results)['skip_1000'] and not control.get('force_all_steps', False)):
                    skipped.append(step)
                    write(root / 'status.json', dict(status='skipping', skipped=skipped, completed=completed, decision=stopping_decision(results)))
                    continue
                write(root / 'status.json', dict(status='running', current_step=step, completed=completed, skipped=skipped, updated=time.time()))
                results[step] = run_stage(root, plan, step)
                for v in 'AB':
                    # Identical policy contract except the checkpoint path and training step.
                    old = {k: x for k, x in results[1900][v]['summary']['metadata'].items() if k not in ('checkpoint', 'step')}
                    new = {k: x for k, x in results[step][v]['summary']['metadata'].items() if k not in ('checkpoint', 'step')}
                    if old != new:
                        raise ValueError(f'Policy contract changed for {v} at step {step}')
                completed.append(step)
                decision = analysis(root, results)
                print(json.dumps(dict(stage_complete=step, successes={v: results[step][v]['summary']['successes'] for v in 'AB'}, decision=decision)), flush=True)
            write(root / 'status.json', dict(status='complete', completed=completed, skipped=skipped, updated=time.time()))
            write(root / 'progress.json', dict(status='complete', completed_steps=completed, skipped_steps=skipped, updated=time.time()))
            code = 0
        except BaseException as error:
            failure = dict(status='failed', completed=completed, error=repr(error), updated=time.time())
            write(root / 'status.json', failure)
            write(root / 'progress.json', failure)
            raise
        finally:
            (root / 'queue.exitcode').write_text(str(code) + '\n')


def launch(args):
    devices = resolve_gpus(args.gpus, os.environ.get('CUDA_VISIBLE_DEVICES')).split(',')
    if len(devices) != 2 or not all(d.isdigit() for d in devices):
        raise ValueError('Select exactly two GPUs using numeric device indices')
    if args.resume:
        root = args.resume.resolve()
        with (root / 'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(root / 'plan.json')
        if devices != plan['devices']:
            raise ValueError('Resume with the same visible GPU selection')
    else:
        root = (args.output or P.RESULTS_ROOT / ('eval_early_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))).resolve()
        plan = dict(train_root=str(args.train_root.resolve()), reference=str(args.reference.resolve()), steps=[1700, 1400, 1000], episodes=20, devices=devices,
                    early_stop_rule='After 1400 only: A and B both monotonic 1400<=1700<=1900, endpoint gain>=5pp, paired exact two-sided p<=.025 each; otherwise run 1000')
        for step in plan['steps']:
            for v in 'AB':
                if not (args.train_root / v / f'weights_{step:06d}.pt').is_file():
                    raise FileNotFoundError(f'Missing {v} checkpoint {step}')
        reference = {v: load_result(args.reference / f'closed_loop_{v}', v, 1900, 20) for v in 'AB'}
        paired(reference['A'], reference['B'])
    if args.dry_run:
        print(json.dumps(dict(output=str(root), **plan), indent=2))
        return
    probe = "import torch; assert torch.cuda.device_count()==2, 'Two visible GPUs required'; print([(torch.cuda.get_device_name(i), round(torch.cuda.mem_get_info(i)[0]/2**30,2)) for i in range(2)])"
    subprocess.run([str(P.POLICY_PYTHON), '-c', probe], env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices)), check=True)
    # Containers may preserve Python environments while losing system GL libraries.
    # Check both actual render devices before paying for two large model loads.
    for device in devices:
        subprocess.run([str(P.SIM_PYTHON), '-m', 'gazewam.doctor', '--probe', 'sim'], cwd=P.ROOT,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=device, MUJOCO_EGL_DEVICE_ID=device,
                                MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl'), check=True)
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
        write(root / 'plan.json', plan)
        write(root / 'control.json', dict(stop_after_current_stage=False, skip_steps=[], force_all_steps=False))
    (root / 'queue.exitcode').unlink(missing_ok=True)
    with (root / 'queue.log').open('a') as log:
        p = subprocess.Popen([str(P.POLICY_PYTHON), '-m', __name__ if __name__ != '__main__' else 'training.vpp2_adapt.evaluate_checkpoints', '--run', str(root)],
                             cwd=P.ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root / 'queue.pid').write_text(str(p.pid) + '\n')
    print(f'BACKGROUND_EVALUATION_SUBMITTED PID={p.pid}\nOUTPUT {root}\nProgress: {root / "progress.json"}\nControl: {root / "control.json"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root', type=Path, default=P.RESULTS_ROOT / 'train_AB_20261209T070634_436829376Z_3150044')
    p.add_argument('--reference', type=Path, default=P.RESULTS_ROOT / 'eval_AB_1900_20261210T032026')
    p.add_argument('--output', type=Path)
    p.add_argument('--gpus', default='0,1')
    p.add_argument('--dry-run', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--run', type=Path, help=argparse.SUPPRESS)
    group.add_argument('--resume', type=Path)
    args = p.parse_args()
    if args.run:
        def interrupted(signum, frame):
            raise KeyboardInterrupt('Queue terminated')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        run(args.run)
    else:
        launch(args)


if __name__ == '__main__':
    main()
