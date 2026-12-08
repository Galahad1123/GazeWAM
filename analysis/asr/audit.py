"""Validate diagnostic outputs and compare signals on common visible candidates."""
import json,math,subprocess
from pathlib import Path
import numpy as np
from run import rankdata
root=Path(__file__).resolve().parents[2];out=root/'results/vpp2_asr_ab_v1';inputs=root/'artifacts/asr_inputs_v1'
def mask(x):
 m=np.zeros_like(x,dtype=bool);z=x[1:3].reshape(-1);idx=np.argsort(-z,kind='stable')[:math.ceil(len(z)*.2)];m[1:3].reshape(-1)[idx]=True;return m
rows=[];stability=[]
for tid in range(10):
 data=np.load(inputs/f'task{tid:02d}.npz')
 for wi in range(3):
  target=np.zeros((5,14,28),bool);grid=np.arange(14)/14
  for t in [1,2]:
   for b in data['boxes'][wi,1+4*(t-1):1+4*t]/256:
    target[t,:,:14]|=(grid[:,None]<b[3])&(grid[:,None]+1/14>b[1])&(grid[None,:]<b[2])&(grid[None,:]+1/14>b[0])
  for mode in ['normal','black']:
   z=np.load(out/f'task{tid:02d}_w{wi}_{mode}_s42.npz')
   for step in [0,4,9]:
    for layer in [9,19,29,39]:
     k=f's{step}_l{layer}';v=z[k+'_visible'];assert v[:3].all() and not v[3:].any();assert np.all(z[k][~v]==0)
   for key in z.files:assert np.isfinite(z[key]).all(),key
   for signal in ['attention','difference','A','B','random']:
    scores=z['map_'+signal];selected=mask(scores);m=selected[:,:,:14];truth=target[:,:,:14];inter=(m&truth).sum()
    x=scores[1:3].ravel();y=z['map_B'][1:3].ravel();rho=float(np.corrcoef(rankdata(x),rankdata(y))[0,1]) if np.ptp(x)>0 and np.ptp(y)>0 else None
    rows.append(dict(task=tid,window=wi,mode=mode,signal=signal,recall=float(inter/max(1,truth.sum())),precision=float(inter/max(1,m.sum())),wrist_fraction=float(selected[:,:,14:].sum()/selected.sum()),correlation_with_B=rho))
    if wi==1:
     for seed in [43,44]:
      nxt=np.load(out/f'task{tid:02d}_w1_{mode}_s{seed}.npz');other=mask(nxt['map_'+signal]);stability.append(dict(task=tid,mode=mode,signal=signal,seed=seed,iou=float((selected&other).sum()/(selected|other).sum())))
summary={}
for mode in ['normal','black']:
 summary[mode]={}
 for signal in ['attention','difference','A','B','random']:
  rs=[r for r in rows if r['mode']==mode and r['signal']==signal];ss=[r['iou'] for r in stability if r['mode']==mode and r['signal']==signal]
  summary[mode][signal]={k:float(np.mean([r[k] for r in rs if r[k] is not None])) for k in ['recall','precision','wrist_fraction','correlation_with_B']};summary[mode][signal]['seed_top20_iou']=float(np.mean(ss))
(out/'common_visible_metrics.json').write_text(json.dumps(dict(candidate_set='latent times 1 and 2 only, both views; Top20% of this set',summary=summary,rows=rows,stability=stability),indent=2))
checks=[]
for f in sorted(out.glob('task??_overlays.mp4')):
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=nb_frames,avg_frame_rate,width,height','-of','json',str(f)]))['streams'][0]
 assert int(v['nb_frames'])==51 and v['avg_frame_rate']=='5/1' and (v['width'],v['height'])==(1344,576)
 checks.append(f.name)
assert len(checks)==10
assert len(list(out.glob('task*_s*.json')))==100
for mode in ['normal','black']:
 r=json.loads((out/f'task00_w0_{mode}_s42.json').read_text());assert r['action_parity_max_abs']==0
(out/'verification.json').write_text(json.dumps(dict(runs=100,videos=checks,mask_checked_all_primary_samples=True,action_parity='exact zero for both task00 camera conditions',input_main_pixel_error=0,common_visible_candidates='2 future latent layers x 14 x 28'),indent=2))
(out/'DONE.json').write_text(json.dumps(dict(status='complete',runs=100,tasks=10,videos=10,validation='passed'),indent=2))
print(json.dumps(summary,indent=2))
