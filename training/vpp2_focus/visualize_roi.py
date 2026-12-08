"""Full held-out episodes: real RGB with current-time predictions of future-union ROI."""
import argparse,json,sys,types,time,html
from pathlib import Path
import numpy as np,torch,h5py
from PIL import Image,ImageDraw
from hydra.utils import instantiate
from omegaconf import OmegaConf
from .dataset import FocusVideoDataset
from .lora import inject,load_adapter
from .roi_heads import QueryHead,MaskHead

@torch.no_grad()
def main():
 p=argparse.ArgumentParser()
 for name in ['vpp2-repo','weights','dataset','adapter','heads','output']:p.add_argument('--'+name,required=True)
 p.add_argument('--resume',action='store_true');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=a.resume)
 sys.path.insert(0,str(Path(a.vpp2_repo).resolve()/'src'))
 from vpp2.models.wan21_14b.wan_video_dit import rope_apply,flash_attention
 from vpp2.utils.video_io import save_mp4
 torch.set_num_threads(4);torch.manual_seed(42)
 adapter=torch.load(a.adapter,map_location='cpu',weights_only=False);cfg=adapter['config']
 mc=OmegaConf.load(Path(a.vpp2_repo)/'configs/libero/train_video.yaml').model
 assets=Path(a.weights).resolve();mc.model_id=str(assets/'Wan2.1-I2V-14B-480P');mc.tokenizer_model_id=str(Path(mc.model_id)/'google/umt5-xxl');mc.dit_checkpoint_path=str(assets/'libero/video_step010000.pt')
 print('Loading frozen video model',flush=True)
 model=instantiate(mc,model_dtype=torch.bfloat16,device='cuda').eval().requires_grad_(False)
 inject(model.dit,cfg['rank'],cfg['alpha'],cfg['image_projections']);load_adapter(model.dit,adapter['adapter']);model.requires_grad_(False)
 model.dit.use_gradient_checkpointing=False;model._decode_latents=lambda *args,**kw:[]
 cache={}
 def capture(this,x,freqs,self_attn_mask=None):
  q=rope_apply(this.norm_q(this.q(x)),freqs,this.num_heads);k=rope_apply(this.norm_k(this.k(x)),freqs,this.num_heads);v=this.v(x)
  cache['kv']=(k,v)
  return this.o(flash_attention(q,k,v,this.num_heads,ctx_mask=self_attn_mask))
 attn=model.dit.blocks[-1].self_attn;attn.forward=types.MethodType(capture,attn)
 query=QueryHead().cuda().eval();maskhead=MaskHead().cuda().eval()
 for key,head,step in [('query',query,500),('mask',maskhead,300)]:
  state=torch.load(Path(a.heads)/f'heads_{step:06d}.pt',map_location='cpu',weights_only=False)
  assert state['step']==step and state['manifest']['checkpoint_step']==500
  head.load_state_dict({n[len(key)+1:]:v for n,v in state['heads'].items() if n.startswith(key+'.')})
 ds=FocusVideoDataset(a.dataset,split='val');selected=[];seen=set()
 for row in ds.episodes:
  if row['task_id'] not in seen:seen.add(row['task_id']);selected.append(row)
 manifest=dict(arguments=vars(a),episodes=selected,video_lora_step=500,query_step=500,mask_step=300,seed=42,stride=4,fps=5,mask_threshold=.5,temporal_smoothing=False,semantics='current RGB only; predicts union ROI over current + next 3.2s; tail GT unavailable',predicted_video=False)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));reports=[]
 for row in selected:
  tid=row['task_id'];stem=f'task{tid:02d}_demo{row["demo_id"]:03d}'
  if a.resume and (out/f'{stem}.json').exists():
   reports.append(json.loads((out/f'{stem}.json').read_text()));continue
  with h5py.File(Path(a.dataset)/row['path'],'r') as f:rgb=f['rgb'][:];gtboxes=f['focus_box_xyxy'][:]
  prompt=f"A video recorded from a robot's point of view executing the following instruction: {row['language']}"
  context,cmask=ds._context(prompt);frames=[];records=[];times=[]
  for start in range(0,len(rgb),4):
   image=torch.from_numpy(rgb[start].copy()).permute(2,0,1).float()[None]/255
   image=torch.nn.functional.interpolate(image,(224,224),mode='bilinear',align_corners=False,antialias=True)
   inp=torch.cat([image,image],-1)*2-1
   torch.cuda.synchronize();before=time.perf_counter()
   model.infer(prompt=None,input_image=inp,context=context,context_mask=cmask,num_frames=17,num_inference_steps=1,sigma_shift=3,seed=42)
   k,v=cache.pop('kv');box=query(k,v)[0].cpu().numpy();prob=maskhead(k,v)[0].sigmoid().cpu().numpy()
   torch.cuda.synchronize();times.append(time.perf_counter()-before)
   mask=prob>=.5;valid=start+64<len(rgb)
   gt=None
   if valid:
    bs=gtboxes[np.arange(start,start+65,4)];h,w=rgb.shape[1:3];gt=[float(bs[:,0].min()/w),float(bs[:,1].min()/h),float(bs[:,2].max()/w),float(bs[:,3].max()/h)]
   records.append(dict(source_frame=start,time_seconds=start/20,query_box=box.tolist(),mask_probabilities=prob.tolist(),gt_union_box=gt,full_horizon_gt_available=valid))
   base=Image.fromarray(rgb[start]).resize((448,448),Image.Resampling.BILINEAR)
   canvas=Image.new('RGB',(1344,512),'#202020');draw=ImageDraw.Draw(canvas)
   draw.text((8,7),row['language'],fill='white')
   draw.text((8,25),f't={start/20:.2f}s | ROI horizon: now to +3.2s | real RGB (not generated)',fill='white')
   panes=[base.copy(),base.copy(),base.copy()]
   def rectangle(im,b,color):ImageDraw.Draw(im).rectangle([min(447,max(0,float(x)*448)) for x in b],outline=color,width=3)
   if valid:rectangle(panes[0],gt,'lime');rectangle(panes[1],gt,'lime')
   rectangle(panes[1],box,'red')
   region=np.array(Image.fromarray((mask*255).astype('uint8')).resize((448,448),Image.Resampling.NEAREST))>0
   arr=np.array(panes[2]);arr[region]=(.65*arr[region]+.35*np.array([0,200,255])).astype('uint8');panes[2]=Image.fromarray(arr)
   if valid:rectangle(panes[2],gt,'lime')
   labels=['GT future-union ROI (green)' if valid else 'GT unavailable: end of episode','Query 500 (red), GT (green)','Mask 300 (cyan), threshold 0.5']
   for j,pane in enumerate(panes):draw.text((448*j+8,46),labels[j],fill='white');canvas.paste(pane,(448*j,64))
   frames.append(canvas)
   if len(records)%50==0:print(f'task {tid}: {len(records)}/{(len(rgb)+3)//4}',flush=True)
  save_mp4(frames,str(out/f'{stem}.mp4'),fps=5)
  frames[len(frames)//2].save(out/f'{stem}.jpg')
  report=dict(task=tid,demo=row['demo_id'],source_frames=len(rgb),output_frames=len(frames),sample_seconds_mean=float(np.mean(times)),records=records)
  (out/f'{stem}.json').write_text(json.dumps(report,indent=2));reports.append(report)
  print(json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)
  # Incremental gallery: completed tasks are watchable while later tasks run.
  from .roi_gallery import write_gallery
  write_gallery(out,reports)
 (out/'DONE.json').write_text(json.dumps(dict(status='complete',episodes=len(reports),predictions=sum(r['output_frames'] for r in reports))))
if __name__=='__main__':main()
