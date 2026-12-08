"""Write the final paired closed-loop comparison only when both full evaluations exist."""
import json
from pathlib import Path
from training.vpp2_focus.run import write_json

def summarize(root):
 root=Path(root);dirs={v:root/f'closed_loop_{v}' for v in ['A','B']}
 if not all((p/'adapt_summary.json').exists() for p in dirs.values()):return
 summaries={v:json.loads((p/'adapt_summary.json').read_text()) for v,p in dirs.items()}
 n=summaries['A'].get('episodes_per_task',50)
 assert all(s.get('episodes_per_task',50)==n and s['episodes']==10*n and not s['smoke'] for s in summaries.values())
 assert summaries['A']['metadata']['step']==summaries['B']['metadata']['step']
 identities={}
 for v,p in dirs.items():
  rows=[json.loads(x.read_text()) for x in sorted(p.glob('task*_episode*.json'))]
  assert {(r['task_id'],r['episode']) for r in rows}=={(t,e) for t in range(10) for e in range(n)}
  identities[v]=[(r['task_id'],r['episode'],r['seed'],r['init_sha256']) for r in rows]
 assert identities['A']==identities['B'],'A/B initialization or seed mismatch'
 result=dict(common_step=summaries['A']['metadata']['step'],matched_initial_states_and_seeds=True,episodes_per_model=10*n,episodes_per_task=n,max_control_steps=700,models=summaries,success_rate_delta_B_minus_A=summaries['B']['success_rate']-summaries['A']['success_rate'])
 write_json(root/'comparison.json',result)
 lines=['# Full-500 VPP2 A/B LIBERO-10 comparison','',f"Matched training step: {result['common_step']}. All 500 demonstrations were used for training; video previews are training diagnostics. Closed-loop runs use identical official initial states and seeds, {10*n} episodes/model, 700 control steps/episode.",'','| Model | Success | Rate | Policy median s | Policy P95 s | Sampled GPU peak MiB |','|---|---:|---:|---:|---:|---:|']
 for v,s in summaries.items():lines.append(f"| {v} | {s['successes']}/{10*n} | {100*s['success_rate']:.1f}% | {s['policy_seconds']['median']:.3f} | {s['policy_seconds']['p95']:.3f} | {s['gpu_memory']['sampled_peak_mib']} |")
 lines+=['','| Task | A success rate | B success rate |','|---|---:|---:|']
 for t in range(10):lines.append(f"| {t} | {100*summaries['A']['per_task'][str(t)]:.1f}% | {100*summaries['B']['per_task'][str(t)]:.1f}% |")
 (root/'report.md').write_text('\n'.join(lines)+'\n')
