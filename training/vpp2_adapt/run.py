"""One disposable probe or equal-sample training run; paired weights always saved together."""
import argparse,json,time,math,random,statistics,os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from .core import *
from training.vpp2_focus.run import rng_state,restore_rng,write_json,lr_factor

def main():
 p=argparse.ArgumentParser();p.add_argument('--variant',choices=['A','B'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--micro',type=int,default=4);p.add_argument('--steps',type=int,default=15);p.add_argument('--probe',action='store_true');p.add_argument('--deadline',type=float,default=float('inf'));p.add_argument('--resume',type=Path);a=p.parse_args()
 assert a.steps>0
 if not a.resume and a.output.exists() and any(x.name not in ('run.log',) for x in a.output.iterdir()):
  raise RuntimeError('Output is not empty; use --resume or a new output directory')
 if a.resume and a.resume.parent.resolve()!=a.output.resolve():
  raise ValueError('Resume checkpoint must belong to the output directory')
 assert a.micro in (1,2,4);acc=16//a.micro;a.output.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(8);random.seed(42);np.random.seed(42);torch.manual_seed(42)
 ds=Dataset(a.variant,probe=a.probe);order=sample_order(ds,a.steps*16)
 write_json(a.output/'samples.json',order)
 write_json(a.output/'run.json',dict(variant=a.variant,micro=a.micro,accumulation=acc,effective_batch=16,target_steps=a.steps,episodes=500,old_val_in_training=True,probe=a.probe,seed=42,rank=16,alpha=16,lr=1e-4,warmup=100,schedule_steps=2000,video_betas=[.9,.999],action_betas=[.9,.95],implementation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},base_weights={'video':str(WEIGHTS/'libero/video_step010000.pt'),'action':str(WEIGHTS/'libero/action_step030000.pt')},created=time.time(),torch=torch.__version__,dataset_sha256=hashlib.sha256((DATA/'episodes.jsonl').read_bytes()).hexdigest()))
 from gazewam.paths import source_revision, LIBERO_ROOT
 write_json(a.output/'environment.json',dict(vpp2_revision=source_revision(REPO),libero_revision=source_revision(LIBERO_ROOT),python=os.sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),dataset=str(DATA),weights=str(WEIGHTS),source_manifest=json.loads((ROOT/'manifests/sources.json').read_text())))
 print('Loading',a.variant,flush=True);load_start=time.time();model,video,vp,ap,cfg=build();load_seconds=time.time()-load_start
 frozen=[p for p in model.parameters() if not p.requires_grad];versions=[p._version for p in frozen]
 opts=[torch.optim.AdamW(vp,lr=1e-4,betas=(.9,.999),weight_decay=.01,foreach=True),torch.optim.AdamW(ap,lr=1e-4,betas=(.9,.95),weight_decay=.01,foreach=True)]
 sched=[torch.optim.lr_scheduler.LambdaLR(o,lambda s:lr_factor(s,dict(warmup_steps=100,schedule_steps=2000))) for o in opts]
 cache_calls=[0];original=model.mot.prefill_video_cache
 def checked_cache(*args,**kwargs):
  result=original(*args,**kwargs);cache_calls[0]+=1
  def check(x):
   if torch.is_tensor(x):assert not x.requires_grad,'Action KV must be detached'
   elif isinstance(x,dict):
    for v in x.values():check(v)
   elif isinstance(x,(tuple,list)):
    for v in x:check(v)
  check(result);return result
 model.mot.prefill_video_cache=checked_cache
 start_step=0
 if a.resume:
  saved=torch.load(a.resume,map_location='cpu',weights_only=False)
  assert saved['variant']==a.variant and saved['micro']==a.micro
  restore_weights(model,saved)
  for o,s in zip(opts,saved['optimizers']):o.load_state_dict(s)
  for o,s in zip(sched,saved['schedulers']):o.load_state_dict(s)
  restore_rng(saved['rng']);start_step=saved['step']
  if start_step>=a.steps:raise ValueError('--steps must exceed the resumed step')
 initial_v=[p.detach().flatten()[:64].cpu().clone() for p in vp]
 initial_a=ap[0].detach().flatten()[:4096].cpu().clone()
 records=[];last_save=time.time();completed=start_step;save_times=[]
 def save(step,full=False):
  before=time.time();payload=weights(model,a.variant,step)
  path=a.output/f'weights_{step:06d}.pt';tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
  if full:
   payload.update(micro=a.micro,optimizers=[o.state_dict() for o in opts],schedulers=[o.state_dict() for o in sched],rng=rng_state())
   tmp=a.output/'resume.tmp';torch.save(payload,tmp)
   current=a.output/'resume.pt';previous=a.output/'resume_previous.pt'
   if current.exists():current.replace(previous)
   tmp.replace(current)
  save_times.append(time.time()-before);write_json(a.output/'latest.json',dict(step=step,weights=str(path),saved=time.time(),save_seconds=save_times[-1]));return path
 if not a.probe and start_step==0 and not (a.output/'weights_000000.pt').exists():save(0,False)
 for step in range(start_step,a.steps):
  # Conservative stopping buffer for saving; controller owns the absolute deadline.
  estimate=max([r['seconds'] for r in records[-10:]] or [180.])
  if time.time()+estimate+300>a.deadline:break
  for o in opts:o.zero_grad(set_to_none=True)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();began=time.monotonic();vl=[];al=[]
  training_mode(model)
  for micro in range(acc):
   ids=order[step*16+micro*a.micro:step*16+(micro+1)*a.micro]
   batch=default_collate([ds[i] for i in ids]);torch.manual_seed(420000+step*acc+micro)
   with torch.autocast('cuda',dtype=torch.bfloat16):lv=video.training_loss(batch)[0]
   assert torch.isfinite(lv);(lv/acc).backward();vl.append(float(lv.detach()))
   grad_versions=[None if p.grad is None else p.grad._version for p in vp]
   before=cache_calls[0]
   with torch.autocast('cuda',dtype=torch.bfloat16):la=model.training_loss(action_sample(batch))[0]
   assert torch.isfinite(la);(la/acc).backward();al.append(float(la.detach()))
   assert cache_calls[0]==before+1
   assert grad_versions==[None if p.grad is None else p.grad._version for p in vp],'Action loss changed Video LoRA gradients'
   del batch,lv,la
  norms=[float(torch.nn.utils.clip_grad_norm_(ps,1.)) for ps in (vp,ap)]
  assert all(math.isfinite(n) and n>0 for n in norms)
  for o in opts:o.step()
  for s in sched:s.step()
  if step==start_step:
   for o in opts:
    assert all(value.dtype==torch.float32 and value.device.type=='cuda' for state in o.state.values() for key,value in state.items() if key in ('exp_avg','exp_avg_sq'))
  torch.cuda.synchronize();completed=step+1
  assert all(p.grad is None for p in frozen)
  row=dict(step=completed,seconds=time.monotonic()-began,video_loss=float(np.mean(vl)),action_loss=float(np.mean(al)),grad_norms=norms,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,lr=[o.param_groups[0]['lr'] for o in opts])
  records.append(row)
  with (a.output/'steps.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  write_json(a.output/'status.json',dict(**row,target_steps=a.steps,samples_seen=completed*16,updated=time.time(),deadline=None if math.isinf(a.deadline) else a.deadline))
  print(json.dumps(row),flush=True)
  if not a.probe and (completed%25==0 or time.time()-last_save>=1800):
   save(completed,full=completed%100==0 or time.time()-last_save>=1800);last_save=time.time()
 assert versions==[p._version for p in frozen]
 assert any(not torch.equal(old,p.detach().flatten()[:64].cpu()) for old,p in zip(initial_v,vp))
 assert not torch.equal(initial_a,ap[0].detach().flatten()[:4096].cpu())
 path=save(completed,True)
 if a.probe:
  payload=torch.load(path,map_location='cpu',weights_only=False)
  with torch.no_grad():vp[0].add_(1)
  restore_weights(model,payload)
  assert torch.equal(vp[0].detach().cpu(),payload['video_lora'][next(n for n,p in model.video_expert.named_parameters() if p is vp[0])])
  sample=ds[order[0]];before=cache_calls[0]
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   pred=model.infer_action(prompt=None,input_image=sample['video'][:,0].unsqueeze(0).cuda(),proprio=sample['proprio'],context=sample['context'].unsqueeze(0),context_mask=sample['context_mask'].unsqueeze(0),action_horizon=32,num_inference_steps=10,sigma_shift=5.,seed=42,video_seed=43,num_video_frames=17)
  assert cache_calls[0]==before+1 and torch.isfinite(pred['action']).all()
 steady=records[5:] if len(records)>5 else records
 covered={ds.locate(i)[0]['path'] for i in order[:completed*16]}
 write_json(a.output/'summary.json',dict(variant=a.variant,completed_steps=completed,samples=completed*16,episodes_covered=len(covered),median_seconds=statistics.median(r['seconds'] for r in steady),p90_seconds=float(np.quantile([r['seconds'] for r in steady],.9)),peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in records),peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in records),save_seconds=max(save_times),load_seconds=load_seconds,checks_passed=True,weights=str(path)))
 print('COMPLETE',completed,flush=True)
if __name__=='__main__':main()
