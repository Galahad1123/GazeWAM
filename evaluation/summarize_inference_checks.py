"""Build a machine-readable readiness report from completed real inference checks."""
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]
artifacts = root/'artifacts'
models = {}
for model in ('pi05', 'fastwam', 'vpp2', 'openwam'):
    path = artifacts/f'{model}-inference-smoke.json'
    report = json.loads(path.read_text())
    assert report['status'] == 'passed'
    assert report['closed_loop']['status'] == 'passed'
    assert len(report['closed_loop']['infer_seconds']) == 2
    assert report['memory']['sampled_peak_mib'] > 0
    assert not report['memory']['sampling_errors']
    initial = artifacts/f'{model}-inference-smoke-initial.json'
    first = json.loads(initial.read_text()) if initial.exists() else report
    models[model] = dict(status='inference_and_two_chunk_rollout_passed', report=str(path),
        metadata=report['metadata'], first_observed_inference_seconds=first['inferences'][0]['seconds'],
        latest_process_first_inference_seconds=report['inferences'][0]['seconds'],
        latest_process_second_inference_seconds=report['inferences'][1]['seconds'],
        closed_loop_request_seconds=report['closed_loop']['infer_seconds'],
        gpu_after_load_gib=report['memory']['after_load_mib']/1024,
        gpu_sampled_peak_gib=report['memory']['sampled_peak_mib']/1024,
        executed_steps=report['closed_loop']['steps'])
models['groot'] = dict(status='deferred_by_user', reason='Cosmos-Reason2-2B dependency unavailable; inference not validated')
summary = dict(created_at=datetime.now(timezone.utc).isoformat(),
    gpu='NVIDIA RTX PRO 5000 72GB Blackwell', models=models,
    protocol=json.loads((root/'evaluation/protocol.json').read_text()),
    code_versions=json.loads((artifacts/'code_versions.json').read_text()),
    scope='LIBERO-10 task 0, initial state 0; two independent static predictions and two real planning chunks; uint8 black wrist',
    timing='Policy timings include image preprocessing and action conversion; closed-loop timings also include local serialization and RPC; model load and simulator stepping excluded',
    memory='Per-policy PID nvidia-smi used_memory sampled approximately every 0.2 s; short-rollout peak, not a 700-step peak; excludes simulator and desktop processes',
    success_rate_evaluation_completed=False)
out = artifacts/'inference-readiness.json'
out.write_text(json.dumps(summary, indent=2))
print(out)
for model, result in models.items():
    print(model, result)
