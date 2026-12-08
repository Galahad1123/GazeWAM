"""Sequential optimizer probes with isolated processes and resumable records."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/action_optimizer_probe_v1'
MODES = ('native', 'zero_gpu', 'zero_cpu')
PYTHON = ROOT / '.venv-optimizer-probe/bin/python'


def probe_environment():
    env = os.environ.copy()
    env['PATH'] = str(PYTHON.parent) + ':' + env['PATH']
    env.update(
        CUDA_HOME=str(ROOT / '.venv-optimizer-probe/lib/python3.10/site-packages/nvidia/cu13'),
        MAX_JOBS='4', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
    )
    return env


def run(mode, micro, checkpoint, repeat, pilot=False):
    name = f'{mode}_b{micro}_ck{checkpoint}_r{repeat}' + ('_pilot' if pilot else '')
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'summary.json').exists():
        summary = json.loads((dest / 'summary.json').read_text())
        if 'checkpoint_calls' not in summary:
            raise RuntimeError(f'{name}: stale result without checkpoint execution verification')
        return summary
    cmd = [str(PYTHON), '-u', 'training/optimizer_probe/bench.py',
           '--mode', mode, '--micro', str(micro), '--checkpoint', str(checkpoint),
           '--output', str(dest)]
    if pilot:
        cmd += ['--warmup', '0', '--steps', '2']
    print('START', name, flush=True)
    with (dest / 'run.log').open('w') as log:
        process = subprocess.run(cmd, cwd=ROOT, env=probe_environment(), stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        message = (dest / 'run.log').read_text()[-8000:]
        (dest / 'FAILED.json').write_text(json.dumps(dict(code=process.returncode, tail=message), indent=2))
        print('FAILED', name, message[-1400:], flush=True)
        if 'out of memory' in message.lower() and not pilot:
            return None
        raise RuntimeError(name)
    (dest / 'FAILED.json').unlink(missing_ok=True)
    return json.loads((dest / 'summary.json').read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        run(mode, 1, 1, 0, True)
    # Check initial loss agreement before investing in steady-state sweeps.
    losses = {
        mode: json.loads((OUT / f'{mode}_b1_ck1_r0_pilot/records.json').read_text())[0]['loss']
        for mode in MODES
    }
    relative = {mode: abs(value - losses['native']) / max(abs(losses['native']), 1e-6)
                for mode, value in losses.items()}
    (OUT / 'loss_parity.json').write_text(json.dumps(
        dict(initial_losses=losses, relative_error=relative, tolerance=.01), indent=2))
    assert max(relative.values()) < .01, relative
    results = []

    def record(result):
        if result:
            results.append(result)
            (OUT / 'results.json').write_text(json.dumps(results, indent=2))

    for repeat in (1, 2):
        for mode in MODES:
            record(run(mode, 1, 1, repeat))
    for mode in MODES:
        for micro in (2, 4):
            record(run(mode, micro, 1, 1))
        candidates = [row for row in results if row['mode'] == mode]
        if not candidates:
            raise RuntimeError(f'No successful baseline or batch sweep for {mode}')
        best = min(candidates, key=lambda row: row['median_seconds'])
        record(run(mode, best['micro'], 0, 1))
    (OUT / 'DONE.json').write_text(json.dumps(dict(status='complete', runs=len(results))))
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
