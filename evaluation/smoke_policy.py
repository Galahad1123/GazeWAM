"""Load a real checkpoint and run two masked LIBERO action predictions."""
import argparse
import importlib
import json
import time
import subprocess
import threading
import tempfile
from pathlib import Path
import numpy as np
from gpu_metrics import GpuMetrics

p = argparse.ArgumentParser()
p.add_argument('--adapter', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--output', required=True)
p.add_argument('--closed-loop', action='store_true')
p.add_argument('--fixture', default=str(Path(__file__).resolve().parents[1]/'artifacts/libero-smoke-observation.npz'))
args = p.parse_args()
fixture = np.load(args.fixture, allow_pickle=False)
obs = {k: fixture[k] for k in fixture.files if k != 'task'}
assert obs['robot0_eye_in_hand_image'].dtype == np.uint8
assert not obs['robot0_eye_in_hand_image'].any()
module, name = args.adapter.split(':')
metrics = GpuMetrics()
start = time.monotonic()
policy = getattr(importlib.import_module(module), name)(args.checkpoint)
load_seconds = time.monotonic()-start
print('POLICY_LOADED', load_seconds, flush=True)
loaded_mib = metrics.sample()
policy.reset(42)
request = dict(observation=obs, task=str(fixture['task']), history=[], executed_actions=[], sequence=0)
samples = []
for i in range(2):
    # Independent reset avoids pretending duplicated observations are a rollout.
    policy.reset(42)
    metrics.phase = f'inference_{i}'
    start = time.monotonic()
    actions = np.asarray(policy.infer(request))
    seconds = time.monotonic()-start
    process_mib = metrics.sample()
    assert actions.ndim == 2 and actions.shape[1] == 7, actions.shape
    assert actions.shape[0] >= policy.metadata()['replan'], actions.shape
    assert np.isfinite(actions).all()
    samples.append(dict(seconds=seconds, shape=list(actions.shape), minimum=float(actions.min()), maximum=float(actions.max()), process_mib_after=process_mib))
    np.save(str(Path(args.output).with_suffix(''))+f'-actions-{i}.npy', actions)
    print('INFERENCE_OK', samples[-1], flush=True)
report = dict(status='passed', metadata=policy.metadata(), fixture=args.fixture, task=request['task'], load_seconds=load_seconds, inferences=samples)
if args.closed_loop:
    metrics.phase = 'closed_loop'
    from server import make_server
    server = make_server(policy)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = Path(__file__).resolve().parents[1]
    runs = Path(args.output).with_suffix('')
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='run-', dir=runs))/'closed-loop'
    try:
        subprocess.run([str(root/'.venv-client/bin/python'), str(root/'evaluation/client.py'),
            '--model', policy.metadata()['model'], '--port', str(server.server_port),
            '--wrist-mode', policy.metadata().get('wrist_mode', 'black'),
            '--output', str(output), '--tasks', '0', '--episodes', '1', '--smoke-chunks', '2'], check=True)
        episode = json.loads((output/'task00_episode00.json').read_text())
        assert len(episode['infer_seconds']) == 2, 'Two planning calls are required to validate history'
        report['closed_loop'] = dict(status='passed', report=str(output/'task00_episode00.json'),
                                     steps=episode['steps'], infer_seconds=episode['infer_seconds'])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
report['memory'] = metrics.finish()
report['memory']['after_load_mib'] = loaded_mib
print('GPU_MEMORY', report['memory'], flush=True)
Path(args.output).write_text(json.dumps(report, indent=2))
print('SMOKE_PASSED', args.output, flush=True)
