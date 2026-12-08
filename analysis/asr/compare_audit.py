"""Verify the completed 150-window validation comparison and all artifacts."""
import csv,hashlib,json,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];out=ROOT/'results/roi_compare_val_v1';inputs=ROOT/'artifacts/roi_compare_val_inputs_v1'
done=json.loads((out/'DONE.json').read_text());assert done['windows']==150 and done['metric_rows']==6600 and done['visualizations']==300
with (out/'per_window.csv').open() as f:rows=list(csv.DictReader(f))
assert len(rows)==6600
identities=set()
group_keys=['task','demo','window','condition','budget','scope']
queries={tuple(r[k] for k in group_keys):r for r in rows if r['method']=='query500'}
for r in rows:
 identity=tuple(r[k] for k in ['task','demo','window','condition','budget','scope','method']);assert identity not in identities;identities.add(identity)
 for k in ['iou','recall','precision','area']:assert 0<=float(r[k])<=1
 if r['budget']=='query_matched':
  query=queries[tuple(r[k] for k in group_keys)]
  assert r['selected_tokens']==query['selected_tokens']
for demo in range(45,50):
 for tid in range(10):
  d=np.load(inputs/f'demo{demo:03d}'/f'task{tid:02d}.npz');assert d['ids'].shape==(3,17)
  assert json.loads((inputs/f'demo{demo:03d}'/f'task{tid:02d}.json').read_text())['main_pixel_max_error']==0
  for wi in range(3):
   h=np.load(out/'heads'/f'demo{demo:03d}'/f'task{tid:02d}_w{wi}.npz');assert int(h['start'])==int(d['starts'][wi])
   for key in ['query500','mask300','mask500']:assert np.isfinite(h[key]).all() and (h[key]>=0).all() and (h[key]<=1).all()
   for mode in ['normal','black']:
    z=np.load(out/'signals'/f'demo{demo:03d}'/f'task{tid:02d}_w{wi}_{mode}_s42.npz')
    for key in ['raw_attention','raw_B']:assert z[key].shape==(5,14,28) and np.isfinite(z[key]).all()
    assert not z['raw_attention'][3:].any()
links=re.findall(r'(?:href|src)="([^"]+)"',(out/'index.html').read_text())
for link in links:assert (out/link).is_file(),link
report=dict(status='passed',episodes=50,windows=150,head_outputs=150,original_conditions=300,metric_rows=6600,unique_rows=len(identities),images=300,links_checked=len(links),source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'analysis/asr').glob('compare_*.py')})
(out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
