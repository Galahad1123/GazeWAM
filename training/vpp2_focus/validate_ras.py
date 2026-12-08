"""Three-way oracle or predicted ROI validation using a fixed LoRA checkpoint."""
import argparse,contextlib,json,sys,time,statistics
from pathlib import Path
import numpy as np
import torch
import h5py
from PIL import Image,ImageDraw
from hydra.utils import instantiate
from omegaconf import OmegaConf
from .dataset import FocusVideoDataset
from .lora import inject,load_adapter
from .ras import RegionRefresh


def main():
 p=argparse.ArgumentParser()
 for key in ['vpp2-repo','weights','dataset','adapter','output']:p.add_argument('--'+key,required=True)
 p.add_argument('--heads')
 p.add_argument('--roi-source',choices=['oracle','query'],default='oracle')
 p.add_argument('--resume',action='store_true')
 a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=a.resume)
 sys.path.insert(0,str(Path(a.vpp2_repo).resolve()/'src'))
 from vpp2.utils.video_io import save_mp4
 torch.set_num_threads(4);torch.manual_seed(42)
 saved=torch.load(a.adapter,map_location='cpu',weights_only=False);cfg=saved['config']
 mc=OmegaConf.load(Path(a.vpp2_repo)/'configs/libero/train_video.yaml').model
 assets=Path(a.weights).resolve();mc.model_id=str(assets/'Wan2.1-I2V-14B-480P')
 mc.tokenizer_model_id=str(Path(mc.model_id)/'google/umt5-xxl');mc.dit_checkpoint_path=str(assets/'libero/video_step010000.pt')
 print('Loading checkpoint',saved['step'],flush=True)
 model=instantiate(mc,model_dtype=torch.bfloat16,device='cuda').eval().requires_grad_(False)
 inject(model.dit,cfg['rank'],cfg['alpha'],cfg['image_projections']);load_adapter(model.dit,saved['adapter']);model.requires_grad_(False)
 model.dit.use_gradient_checkpointing=False
 selected={}
 if a.roi_source=='query':
  from .roi_heads import QueryHead,box_mask
  if not a.heads:raise ValueError('--heads required for query ROI')
  head_state=torch.load(a.heads,map_location='cpu',weights_only=False)
  assert head_state['step']==500 and head_state['manifest']['checkpoint_step']==saved['step']
  head=QueryHead().cuda().eval().requires_grad_(False)
  head.load_state_dict({n[6:]:v for n,v in head_state['heads'].items() if n.startswith('query.')})
  def selector(k,v):
   box=head(k,v)
   spatial=box_mask(box)
   spatial=torch.nn.functional.max_pool2d(spatial[:,None].float(),3,1,1)[0,0].bool()
   full=torch.cat([spatial,spatial],dim=-1)[None].expand(5,-1,-1).clone();full[0]=True
   selected['box']=box[0].detach().cpu().tolist()
   selected['active_fraction']=float(full.float().mean())
   return full.flatten().nonzero().flatten()

 ds=FocusVideoDataset(a.dataset,split='val');records=[];seen=set();captured={}
 if a.resume and (out/'metrics.json').exists():
  prior=json.loads((out/'metrics.json').read_text());assert prior['adapter']==a.adapter and prior['checkpoint_step']==saved['step'] and prior.get('roi_source','oracle')==a.roi_source
  records=prior['records'];seen={r['task'] for r in records}
 decode=model._decode_latents
 def capture(x,**kw):captured['latent']=x.detach().clone();return decode(x,**kw)
 model._decode_latents=capture
 def infer(sample,steps,active=None):
  events=[]
  def before(m,args,kw):
   s=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);s.record();events.append((s,e))
  def after(m,args,output):events[-1][1].record()
  region=RegionRefresh(model.dit,active) if active is not None else contextlib.nullcontext()
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
  with region,torch.no_grad():
   h1=model.dit.register_forward_pre_hook(before,with_kwargs=True);h2=model.dit.register_forward_hook(after)
   try:r=model.infer(prompt=None,input_image=sample['video'][:,0],num_frames=17,context=sample['context'],context_mask=sample['context_mask'],num_inference_steps=steps,sigma_shift=3,seed=42)
   finally:h1.remove();h2.remove()
  torch.cuda.synchronize()
  stats=dict(seconds=time.perf_counter()-start,dit_seconds=sum(s.elapsed_time(e) for s,e in events)/1000,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
  return r['video'],stats,region.trace if active is not None else []
 for i,row in enumerate(ds.episodes):
  tid=row['task_id']
  if tid in seen:continue
  seen.add(tid);index=ds.offsets[i];sample=ds[index];row,start=ds.locate(index)
  ids=np.arange(start,start+65,4)
  with h5py.File(Path(a.dataset)/row['path'],'r') as f:
   boxes=f['focus_box_xyxy'][ids];height,width=f['rgb'].shape[1:3]
  # Union all future boxes; quantize conservatively, then add one token halo.
  x1=max(0,int(np.floor(boxes[:,0].min()/width*14))-1);x2=min(14,int(np.ceil(boxes[:,2].max()/width*14))+1)
  y1=max(0,int(np.floor(boxes[:,1].min()/height*14))-1);y2=min(14,int(np.ceil(boxes[:,3].max()/height*14))+1)
  mask=torch.zeros(5,14,28,dtype=torch.bool);mask[0]=True
  for offset in [0,14]:mask[:,y1:y2,x1+offset:x2+offset]=True
  active=mask.flatten().nonzero().flatten()
  stem=f'task{tid:02d}';predictions={};task=dict(task=tid,source=row['path'],source_indices=ids.tolist(),active_fraction=float(mask.float().mean()),token_box=[x1,y1,x2,y2],groups={})
  if not records:
   _,_,_=infer(sample,10);reference=captured['latent'].clone()
   _,_,_=infer(sample,10,torch.arange(mask.numel()))
   difference=(reference-captured['latent']).abs()
   parity=dict(max_abs=float(difference.max()),mean_abs=float(difference.mean()))
   torch.testing.assert_close(reference,captured['latent'],atol=0.002,rtol=0.002)
   (out/'parity.json').write_text(json.dumps(parity,indent=2));print('Full-token parity',parity,flush=True)
   del reference,difference
  truth=((sample['video'].permute(1,2,3,0).numpy()+1)*127.5).clip(0,255).astype('uint8')
  save_mp4([Image.fromarray(x) for x in truth],str(out/f'{stem}_target.mp4'),fps=5)
  for name,steps,roi in [('full1',1,None),('full10',10,None),('roi10',10,selector if a.roi_source=='query' else active)]:
   infer(sample,steps,roi) # unmeasured warmup
   runs=[]
   for repeat in range(3):
    frames,stats,trace=infer(sample,steps,roi);runs.append(stats)
   prediction=np.stack([np.array(f) for f in frames]);predictions[name]=prediction
   save_mp4(frames,str(out/f'{stem}_{name}.mp4'),fps=5)
   task['groups'][name]=dict(runs=runs,median_seconds=statistics.median(x['seconds'] for x in runs),median_dit_seconds=statistics.median(x['dit_seconds'] for x in runs),trace=trace)
  if a.roi_source=='query':
   task['oracle_active_fraction']=task['active_fraction'];task['active_fraction']=selected['active_fraction'];task['predicted_box']=selected['box']
  roi=np.concatenate([sample['focus_mask'].squeeze(0).numpy()>=.99]*2,axis=2)[1:]
  for name,pred in predictions.items():
   err=np.abs(pred[1:].astype(float)-truth[1:])
   ref=np.abs(pred[1:].astype(float)-predictions['full10'][1:].astype(float))
   task['groups'][name].update(mae_gt_roi=float(err[roi].mean()),mae_gt_outside=float(err[~roi].mean()),mae_vs_full10_roi=float(ref[roi].mean()),mae_vs_full10_outside=float(ref[~roi].mean()))
  task['speedup']=task['groups']['full10']['median_seconds']/task['groups']['roi10']['median_seconds']
  composite=[]
  for f in range(17):
   canvas=Image.new('RGB',(448*4,256),'#202020');d=ImageDraw.Draw(canvas)
   for col,(label,video) in enumerate([('target',truth)]+list(predictions.items())):
    d.text((448*col+5,5),label,fill='white');canvas.paste(Image.fromarray(video[f]),(448*col,26))
   composite.append(canvas)
  save_mp4(composite,str(out/f'{stem}_comparison.mp4'),fps=5)
  sheet=Image.new('RGB',(1792,750))
  for n,f in enumerate([5,10,16]):sheet.paste(composite[f],(0,n*250))
  sheet.save(out/f'{stem}_contact.jpg')
  records.append(task);(out/'metrics.json').write_text(json.dumps(dict(checkpoint_step=saved['step'],adapter=a.adapter,oracle=a.roi_source=='oracle',roi_source=a.roi_source,heads=a.heads,records=records),indent=2))
  print(json.dumps(dict(task=tid,active_fraction=task['active_fraction'],speedup=task['speedup'])),flush=True)
 (out/'index.html').write_text('<meta charset="utf-8"><h1>ROI comparison: target | full1 | full10 | roi10</h1>'+''.join(f'<h2>task{r["task"]:02d}</h2><video controls width="1400" src="task{r["task"]:02d}_comparison.mp4"></video>' for r in records))
 (out/'DONE.json').write_text(json.dumps(dict(tasks=len(records),status='complete')))
if __name__=='__main__':main()
