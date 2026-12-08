"""Original VPP2 A/B diagnostic signals; no model edits or training."""
import argparse,hashlib,json,sys,time,math
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf


def rankdata(x,method="average"):
 z=np.asarray(x).reshape(-1);order=np.argsort(z,kind="stable");vals=z[order];starts=np.r_[0,np.flatnonzero(np.diff(vals))+1];ends=np.r_[starts[1:],len(z)]
 result=np.empty(len(z),dtype=np.float32)
 result[order]=np.repeat((starts+ends-1)/2+1,ends-starts)
 return result

def ranks(x):
 x=np.asarray(x);z=x[1:];out=np.zeros_like(x,dtype=np.float32)
 if np.ptp(z)>0:
  r=rankdata(z,method='average').reshape(z.shape);out[1:]=(r-r.min())/(r.max()-r.min())
 return out


def topmask(x,ratio):
 z=x[1:].reshape(-1);ids=np.argsort(-z,kind='stable')[:math.ceil(len(z)*ratio)]
 m=np.zeros_like(x,dtype=bool);flat=m[1:].reshape(-1);flat[ids]=True
 return m


def metrics(maps,boxes):
 target=np.zeros((5,14,28),bool)
 for t in range(1,5):
  bs=boxes[1+(t-1)*4:1+t*4]/256
  for b in bs:
   x=np.arange(14)/14;y=x
   target[t,:,:14]|=((y[:,None]<b[3])&((y[:,None]+1/14)>b[1])&(x[None,:]<b[2])&((x[None,:]+1/14)>b[0]))
 out={}
 for name,m in maps.items():
  for ratio in [.1,.2,.3,.5]:
   selected=topmask(m,ratio);main=selected[:,:,:14];truth=target[:,:,:14];inter=(main&truth).sum()
   dil=F.max_pool2d(torch.tensor(selected.reshape(5,14,2,14).transpose(0,2,1,3).copy()).float().reshape(10,1,14,14),3,1,1).bool().numpy().reshape(5,2,14,14)
   out[f'{name}_{ratio}']=dict(recall=float(inter/max(truth.sum(),1)),precision=float(inter/max(main.sum(),1)),wrist_fraction=float(selected[:,:,14:].sum()/max(selected.sum(),1)),temporal_counts=selected.sum((1,2)).tolist(),selected_tokens=int(selected.sum()),halo_future_fraction=float(dil[1:].mean()))
 corr={}
 for name in ['attention','difference','A']:
  x=maps[name][1:].ravel();y=maps['B'][1:].ravel()
  corr[name]=float(np.corrcoef(rankdata(x),rankdata(y))[0,1]) if np.ptp(x)>0 and np.ptp(y)>0 else None
 return dict(selection=out,correlation_with_B=corr)


def main():
 p=argparse.ArgumentParser()
 for k in ['repo','weights','dataset','inputs','output']:p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--demos',type=int,nargs='+');p.add_argument('--primary-only',action='store_true');p.add_argument('--compact',action='store_true');p.add_argument('--tasks',type=int,nargs='+',default=list(range(10)));p.add_argument('--resume',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(a.repo.resolve()/'src'))
 from vpp2.libero.eval_helpers import compose_libero_camera_views
 from vpp2.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
 from vpp2.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
 torch.set_num_threads(4);torch.manual_seed(42)
 cfg=OmegaConf.load(a.repo/'configs/libero/train_action.yaml');assets=a.weights.resolve()
 cfg.model.model_id=str(assets/'Wan2.1-I2V-14B-480P');cfg.model.tokenizer_model_id=str(assets/'Wan2.1-I2V-14B-480P/google/umt5-xxl');cfg.model.dit_checkpoint_path=str(assets/'libero/video_step010000.pt');cfg.model.action_dit_pretrained_path=None;cfg.model.skip_dit_load_from_pretrain=True;cfg.model.load_text_encoder=False;cfg.model.tokenizer_max_len=128
 print('Loading original video/action weights',flush=True)
 model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda');model.load_checkpoint(str(assets/'libero/action_step030000.pt'),video_checkpoint_override=cfg.model.dit_checkpoint_path);model.to('cuda').eval().requires_grad_(False)
 processor=instantiate(cfg.data.train.processor).eval();processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(assets/'libero/dataset_stats.json')))
 layers=[9,19,29,39];steps=[0,4,9];original=model.mot._mixed_attention;capture={};latents=[];counter=[0];enabled=[False];diagnostic_seconds=[0.]
 def hook(q_cat,k_cat,v_cat,attention_mask,num_heads=None):
  if q_cat.shape[1]==32:
   step,layer=divmod(counter[0],model.mot.num_layers);counter[0]+=1
   if enabled[0] and step in steps and layer in layers:
    torch.cuda.synchronize();t0=time.perf_counter();h=num_heads or model.mot.num_heads
    q=q_cat.reshape(1,-1,h,q_cat.shape[-1]//h).transpose(1,2).float();k=k_cat.reshape(1,-1,h,k_cat.shape[-1]//h).transpose(1,2).float()
    mask=attention_mask.bool()
    if mask.ndim==2:mask=mask[None,None]
    elif mask.ndim==3:mask=mask[:,None]
    nv=k.shape[-2]-q.shape[-2];assert nv==1960,nv
    # Heads are processed in chunks to avoid retaining the entire matrix.
    headmeans=[];querysum=None;maskedmax=0.
    for first in range(0,h,4):
     logits=q[:,first:first+4]@k[:,first:first+4].transpose(-1,-2)/math.sqrt(q.shape[-1]);maskpart=mask if mask.shape[1]==1 else mask[:,first:first+4]
     weights=logits.masked_fill(~maskpart,-torch.inf).softmax(-1)
     assert torch.isfinite(weights).all()
     maskedmax=max(maskedmax,float(weights.masked_select(~maskpart.expand_as(weights)).abs().max()) if (~maskpart).any() else 0.)
     video=weights[0,:,:,:nv];headmeans.append(video.mean(1).cpu().numpy());part=video.sum(0).cpu().numpy();querysum=part if querysum is None else querysum+part
    headmeans=np.concatenate(headmeans);querymeans=querysum/h
    capture[f's{step}_l{layer}_heads']=headmeans;capture[f's{step}_l{layer}_queries']=querymeans;capture[f's{step}_l{layer}']=headmeans.mean(0).reshape(5,14,28)
    capture[f's{step}_l{layer}_visible']=mask[0,0,:,:nv].any(0).cpu().numpy().reshape(5,14,28)
    assert maskedmax==0
    torch.cuda.synchronize();diagnostic_seconds[0]+=time.perf_counter()-t0
  return original(q_cat=q_cat,k_cat=k_cat,v_cat=v_cat,attention_mask=attention_mask,num_heads=num_heads)
 model.mot._mixed_attention=hook
 def decode(z,**kw):latents.append(z.detach().float().cpu());return []
 model._decode_latents=decode
 def infer(inp,proprio,context,cmask,seed,record,full=True):
  capture.clear();latents.clear();counter[0]=0;enabled[0]=record;diagnostic_seconds[0]=0.
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
  result=model.infer_action(prompt=None,input_image=inp,action_horizon=32,proprio=proprio,context=context,context_mask=cmask,num_inference_steps=10,sigma_shift=5.,seed=seed,video_seed=seed+1,rand_device='cpu',num_video_frames=17,return_one_step_video=full,return_full_video=full,full_video_num_inference_steps=10)
  torch.cuda.synchronize();timing=dict(seconds=time.perf_counter()-t,diagnostic_seconds=diagnostic_seconds[0],peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
  return result,timing
 manifest=dict(weights=str(assets),tasks=a.tasks,seeds=[42,43,44],layers=layers,action_steps=steps,action_inference_steps=10,sigma_shift=5.,video_seed_offset=1,video_steps=[1,10],video_layout='5 x 14 x 28; primary left, wrist right',input_origin='exact restored states; primary pixel equality checked',demos=a.demos or [45],primary_only=a.primary_only,compact=a.compact,future_truth_used_for_selection=False,attention_video_visible_frames=cfg.model.action_visible_video_frames,timing='action plus shared 1/10-step video trajectory; VAE decode disabled; attention diagnostic measured separately')
 (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
 for demo,tid in [(d,t) for d in (a.demos or [45]) for t in a.tasks]:
  input_dir=a.inputs/f'demo{demo:03d}' if a.demos else a.inputs
  output_dir=a.output/f'demo{demo:03d}' if a.demos else a.output;output_dir.mkdir(parents=True,exist_ok=True)
  data=np.load(input_dir/f'task{tid:02d}.npz');prompt=DEFAULT_PROMPT.format(task=str(data['language']));textpath=a.dataset/'text_cache'/f'{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan21i2v14b480p.pt';payload=torch.load(textpath,map_location='cpu',weights_only=True);context=payload['context'].clone();context[~payload['mask'].bool()]=0;cmask=torch.ones_like(payload['mask'],dtype=torch.bool)
  for wi in range(3):
   for mode in ['normal','black']:
    for seed in ([42,43,44] if wi==1 and not a.primary_only else [42]):
     stem=f'task{tid:02d}_w{wi}_{mode}_s{seed}';dest=output_dir/f'{stem}.npz'
     if a.resume and dest.exists() and dest.with_suffix('.json').exists():continue
     views=data['rgb'][wi,0].copy()
     if mode=='black':views[1]=0
     rgb=compose_libero_camera_views({'image':views[0],'wrist_image':views[1]},concatenation='horizontal',image_shapes=[[3,224,224]]*2,num_cameras=2,preprocess_mode='training_exact')
     inp=torch.from_numpy(rgb.copy()).permute(2,0,1)[None]*(2/255)-1
     state={'state':{'default':torch.from_numpy(data['proprio'][wi].copy())[None]}}
     proprio=processor.normalizer.forward(processor.action_state_transform(state))['state']['default']
     parity=None;baseline_timing=None
     if demo==(a.demos or [45])[0] and tid==0 and wi==0:
      baseline,baseline_timing=infer(inp,proprio,context,cmask,seed,False)
     result,timing=infer(inp,proprio,context,cmask,seed,True)
     if demo==(a.demos or [45])[0] and tid==0 and wi==0:
      parity=float((baseline['action']-result['action']).abs().max());assert parity==0,parity
     assert len(latents)==2 and latents[0].shape==(1,16,5,28,56),[z.shape for z in latents]
     z1,z10=latents;d=torch.zeros_like(z1[:,0]);d[:,1:]=(z1[:,:,1:]-z1[:,:,:-1]).square().mean(1).sqrt();b=(z1-z10).square().mean(1)
     def pool(z):return F.avg_pool2d(z[0,:,None],2,2)[:,0].numpy()
     attention=np.mean([capture[f's0_l{l}'] for l in layers],0)
     raw=dict(attention=attention,difference=pool(d),B=pool(b));maps={k:ranks(v) for k,v in raw.items()};maps['A']=ranks(maps['attention']*(1+maps['difference']));maps['random']=np.random.default_rng([seed,tid,wi]).random((5,14,28)).astype('float32');maps['random'][0]=0
     arrays={**{f'raw_{k}':v for k,v in raw.items()},**{f'map_{k}':v for k,v in maps.items()},**capture,'action':result['action'].numpy()}
     if a.compact:arrays={k:arrays[k] for k in ['raw_attention','raw_B']}
     np.savez_compressed(dest,**arrays)
     report=dict(demo=demo,task=tid,window=wi,start=int(data['starts'][wi]),mode=mode,seed=seed,timing=timing,baseline_timing=baseline_timing,action_parity_max_abs=parity,metrics=metrics(maps,data['boxes'][wi]))
     dest.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='metrics'}),flush=True)
 (a.output/'DONE.json').write_text(json.dumps(dict(status='complete',tasks=a.tasks)))
if __name__=='__main__':
 with torch.inference_mode():main()
