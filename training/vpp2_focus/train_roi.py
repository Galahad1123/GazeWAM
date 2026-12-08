"""Train two independent ROI heads sharing only frozen first-pass K/V extraction."""
from gazewam.paths import source_revision
import argparse,json,sys,time,types,random,statistics,hashlib,subprocess
from pathlib import Path
import torch,numpy as np,h5py
from PIL import Image,ImageDraw
from hydra.utils import instantiate
from omegaconf import OmegaConf
from .dataset import FocusVideoDataset
from .lora import inject,load_adapter
from .roi_heads import QueryHead,MaskHead,losses,overlap,box_mask


def main():
 p=argparse.ArgumentParser()
 for name in ['vpp2-repo','weights','dataset','adapter','output']:p.add_argument('--'+name,required=True)
 p.add_argument('--steps',type=int,default=500);p.add_argument('--batch',type=int,default=16)
 p.add_argument('--probe',action='store_true');p.add_argument('--resume')
 a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=bool(a.resume))
 sys.path.insert(0,str(Path(a.vpp2_repo).resolve()/'src'))
 from vpp2.models.wan21_14b.wan_video_dit import rope_apply,flash_attention
 torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
 saved=torch.load(a.adapter,map_location='cpu',weights_only=False);cfg=saved['config']
 mc=OmegaConf.load(Path(a.vpp2_repo)/'configs/libero/train_video.yaml').model
 assets=Path(a.weights).resolve();mc.model_id=str(assets/'Wan2.1-I2V-14B-480P');mc.tokenizer_model_id=str(Path(mc.model_id)/'google/umt5-xxl');mc.dit_checkpoint_path=str(assets/'libero/video_step010000.pt')
 print('Loading frozen model',flush=True)
 model=instantiate(mc,model_dtype=torch.bfloat16,device='cuda').eval().requires_grad_(False)
 inject(model.dit,cfg['rank'],cfg['alpha'],cfg['image_projections']);load_adapter(model.dit,saved['adapter']);model.requires_grad_(False)
 model.dit.use_gradient_checkpointing=False;model._decode_latents=lambda *args,**kw: []
 cache={};attn=model.dit.blocks[-1].self_attn
 def capture(this,x,freqs,self_attn_mask=None):
  q=rope_apply(this.norm_q(this.q(x)),freqs,this.num_heads)
  k=rope_apply(this.norm_k(this.k(x)),freqs,this.num_heads);v=this.v(x)
  cache['kv']=(k.detach(),v.detach())
  return this.o(flash_attention(q,k,v,this.num_heads,ctx_mask=self_attn_mask))
 attn.forward=types.MethodType(capture,attn)
 heads=torch.nn.ModuleDict({'query':QueryHead(),'mask':MaskHead()}).cuda()
 params=list(heads.parameters());opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
 scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1.,(s+1)/20))
 rng=np.random.default_rng(42)
 train=FocusVideoDataset(a.dataset,split='train');val=FocusVideoDataset(a.dataset,split='val')
 assert not ({r['path'] for r in train.episodes}&{r['path'] for r in val.episodes})
 def read(ds,index):
  row,start=ds.locate(index)
  with h5py.File(Path(a.dataset)/row['path'],'r') as f:
   rgb=f['rgb'][start];boxes=f['focus_box_xyxy'][np.arange(start,start+65,4)]
  h,w=rgb.shape[:2];b=np.array([boxes[:,0].min()/w,boxes[:,1].min()/h,boxes[:,2].max()/w,boxes[:,3].max()/h],np.float32)
  image=torch.from_numpy(rgb.copy()).permute(2,0,1).float()[None]/255
  image=torch.nn.functional.interpolate(image,(224,224),mode='bilinear',align_corners=False,antialias=True)
  image=torch.cat([image,image],-1)*2-1
  prompt=f"A video recorded from a robot's point of view executing the following instruction: {row['language']}"
  context,mask=ds._context(prompt)
  # No future RGB/focus, alpha or box is ever passed to feature extraction.
  inputs=dict(input_image=image,context=context,context_mask=mask)
  return inputs,torch.from_numpy(b)[None].cuda(),row,start
 @torch.no_grad()
 def extract(inputs,seed):
  assert set(inputs)=={'input_image','context','context_mask'}
  model.infer(prompt=None,**inputs,num_frames=17,num_inference_steps=1,sigma_shift=3,seed=int(seed))
  return cache.pop('kv')
 manifest=dict(arguments=vars(a),checkpoint_step=saved['step'],feature='block39.self_attn: normalized RoPE K and V, first pure-noise forward',model=OmegaConf.to_container(mc,resolve=True),head_parameters={n:sum(p.numel() for p in h.parameters()) for n,h in heads.items()},torch=torch.__version__,gpu=torch.cuda.get_device_name(),vpp2_commit=source_revision(a.vpp2_repo),dataset_sha256=hashlib.sha256((Path(a.dataset)/'episodes.jsonl').read_bytes()).hexdigest())
 (out/'run.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest['head_parameters']),flush=True)
 start_step=0
 if a.resume:
  state=torch.load(a.resume,map_location='cpu',weights_only=False)
  assert state['manifest']['dataset_sha256']==manifest['dataset_sha256'] and state['manifest']['checkpoint_step']==manifest['checkpoint_step']
  heads.load_state_dict(state['heads']);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);rng.bit_generator.state=state['rng'];start_step=state['step']
 def save(step):
  state=dict(heads=heads.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng.bit_generator.state,step=step,manifest=manifest)
  tmp=out/'resume.tmp';torch.save(state,tmp);tmp.replace(out/'resume.pt')
  torch.save(dict(heads=heads.state_dict(),step=step,manifest=manifest),out/f'heads_{step:06d}.pt')
 @torch.no_grad()
 def validate(step):
  heads.eval();rows=[]
  for i,row in enumerate(val.episodes):
   if a.probe and i>=3:break
   count=val.offsets[i+1]-val.offsets[i];index=val.offsets[i]+count//2
   inputs,target,_,start=read(val,index);k,v=extract(inputs,42)
   box=heads['query'](k,v);mask=heads['mask'](k,v).sigmoid()>=.5
   iou,_,coverage,area=overlap(box,target);truth=box_mask(target)
   inter=(mask&truth).sum();union=(mask|truth).sum()
   record=dict(task=row['task_id'],demo=row['demo_id'],start=start,box=box[0].tolist(),target=target[0].tolist(),box_iou=float(iou),box_coverage=float(coverage),box_area=float(area),mask_iou=float(inter/union.clamp(min=1)),mask_recall=float(inter/truth.sum().clamp(min=1)),mask_area=float(mask.float().mean()))
   rows.append(record)
   if i%5==0:
    im=Image.fromarray(((inputs['input_image'][0,:,:,:224].permute(1,2,0).numpy()+1)*127.5).astype('uint8'));im=im.resize((448,448));d=ImageDraw.Draw(im)
    for b,color in [(target[0],'lime'),(box[0],'red')]:d.rectangle([float(x)*448 for x in b],outline=color,width=3)
    im.save(out/f'step{step:06d}_task{row["task_id"]:02d}_boxes.png')
    Image.fromarray((mask[0].cpu().numpy()*255).astype('uint8')).resize((448,448),Image.Resampling.NEAREST).save(out/f'step{step:06d}_task{row["task_id"]:02d}_mask.png')
  keys=['box_iou','box_coverage','box_area','mask_iou','mask_recall','mask_area'];means={key:statistics.mean(r[key] for r in rows) for key in keys}
  (out/f'validation_{step:06d}.json').write_text(json.dumps(dict(means=means,samples=rows),indent=2));print('validation',step,means,flush=True);heads.train()
 validate(start_step)
 records=[]
 for step in range(start_step,a.steps):
  torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();before=time.perf_counter();opt.zero_grad(set_to_none=True);tot=[0.,0.]
  for j in range(a.batch):
   inputs,target,_,_=read(train,int(rng.integers(len(train))));k,v=extract(inputs,rng.integers(2**31))
   box=heads['query'](k,v);mask=heads['mask'](k,v);ql,ml=losses(box,mask,target)
   if not torch.isfinite(ql+ml):raise RuntimeError('nonfinite loss')
   ((ql+ml)/a.batch).backward();tot[0]+=float(ql.detach())/a.batch;tot[1]+=float(ml.detach())/a.batch
   del k,v,box,mask,ql,ml
  for name,head in heads.items():
   grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
   assert float(grad)>0,name
  assert all(p.grad is None and not p.requires_grad for p in model.parameters())
  opt.step();scheduler.step();torch.cuda.synchronize()
  record=dict(step=step+1,query_loss=tot[0],mask_loss=tot[1],seconds=time.perf_counter()-before,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
  records.append(record)
  with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  print(json.dumps(record),flush=True)
  if (step+1)%100==0:save(step+1);validate(step+1)
 save(a.steps)
 if a.steps%100:validate(a.steps)
 # Verify checkpoint serialization on both heads.
 state=torch.load(out/'resume.pt',map_location='cpu',weights_only=False)
 assert all(torch.equal(x.cpu(),state['heads'][n]) for n,x in heads.state_dict().items())
 summary=dict(status='complete',steps=a.steps,median_seconds=statistics.median(x['seconds'] for x in records[1:] or records),peak_allocated_GiB=max(x['peak_allocated_GiB'] for x in records),head_serialization_exact=True)
 (out/'DONE.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
