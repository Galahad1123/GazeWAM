"""Disposable Action-only optimizer benchmark; original checkpoints remain read-only."""
import argparse,json,os,sys,time,threading,resource,statistics
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import default_collate
from hydra.utils import instantiate
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'video-prediction-policy-2/src'))
from training.vpp2_focus.dataset import FocusVideoDataset
from training.optimizer_probe.data import load_action_sample
class LossModule(nn.Module):
 def __init__(self,model):super().__init__();self.inner=model
 def forward(self,batch):return self.inner.training_loss(batch)[0]
def main():
 p=argparse.ArgumentParser();p.add_argument('--profile',action='store_true');p.add_argument('--mode',choices=['native','zero_gpu','zero_cpu'],required=True);p.add_argument('--micro',type=int,choices=[1,2,4],default=1);p.add_argument('--checkpoint',type=int,choices=[0,1],default=1);p.add_argument('--warmup',type=int,default=5);p.add_argument('--steps',type=int,default=20);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 assert a.warmup>=0 and a.steps>0;assert 4%a.micro==0;acc=4//a.micro;torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
 repo=ROOT.parent/'video-prediction-policy-2';assets=ROOT.parents[1]/'models/VPP2/checkpoints';cfg=OmegaConf.load(repo/'configs/libero/train_action.yaml');cfg.model.model_id=str(assets/'Wan2.1-I2V-14B-480P');cfg.model.tokenizer_model_id=str(Path(cfg.model.model_id)/'google/umt5-xxl');cfg.model.dit_checkpoint_path=str(assets/'libero/video_step010000.pt');cfg.model.skip_dit_load_from_pretrain=True;cfg.model.action_dit_pretrained_path=None;cfg.model.load_text_encoder=False;cfg.model.tokenizer_max_len=128
 print('Loading model',vars(a),flush=True)
 model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda');model.load_checkpoint(str(assets/'libero/action_step030000.pt'),video_checkpoint_override=cfg.model.dit_checkpoint_path);model.to('cuda').eval().requires_grad_(False);model.set_train_mode('action_only')
 for module in [model.action_expert,model.proprio_encoder]:module.to(torch.bfloat16).float().train().requires_grad_(True)
 # MoT gates checkpointing on its own training flag. Avoid recursive train(),
 # which would also switch the frozen Video expert out of eval mode.
 model.mot.training=True
 assert not model.video_expert.training and model.action_expert.training
 checkpoint_calls=[0]
 import torch.utils.checkpoint as checkpoint_module
 original_checkpoint=checkpoint_module.checkpoint
 def counted_checkpoint(*args,**kwargs):
  checkpoint_calls[0]+=1
  return original_checkpoint(*args,**kwargs)
 checkpoint_module.checkpoint=counted_checkpoint
 model.action_expert.use_gradient_checkpointing=bool(a.checkpoint);model.video_expert.use_gradient_checkpointing=False;model.mot.mot_checkpoint_mixed_attn=bool(a.checkpoint)
 (a.output/'resolved_model.yaml').write_text(OmegaConf.to_yaml(cfg.model,resolve=True))
 wrapper=LossModule(model);params=[p for p in model.parameters() if p.requires_grad];n=sum(p.numel() for p in params);frozen=[p for p in model.video_expert.parameters()];versions=[p._version for p in frozen]
 ds=FocusVideoDataset(ROOT.parents[1]/'datasets/libero10_focus_v2',split='train');rng=np.random.default_rng(123);samples=[]
 indices=rng.integers(0,len(ds),size=(a.warmup+a.steps)*4)
 (a.output/'sample_indices.json').write_text(json.dumps(indices.tolist()))
 for i in indices:
  samples.append(load_action_sample(ds,int(i)))
 options=dict(lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=.01)
 engine=None
 if a.mode=='native':opt=torch.optim.AdamW(params,**options,foreach=True)
 else:
  os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT=os.environ.get('PROBE_PORT','29573'),RANK='0',WORLD_SIZE='1',LOCAL_RANK='0')
  import deepspeed
  deepspeed.init_distributed(dist_backend='nccl',auto_mpi_discovery=False)
  if a.mode=='zero_cpu':
   from deepspeed.ops.adam import DeepSpeedCPUAdam
   opt=DeepSpeedCPUAdam(params,adamw_mode=True,fp32_optimizer_states=True,**options)
  else:opt=torch.optim.AdamW(params,**options,foreach=True)
  conf={'train_batch_size':4,'train_micro_batch_size_per_gpu':a.micro,'gradient_accumulation_steps':acc,'bf16':{'enabled':False},'torch_autocast':{'enabled':True,'dtype':'bfloat16'},'gradient_clipping':1.,'zero_allow_untested_optimizer':True,'zero_optimization':{'stage':2,'overlap_comm':False,'contiguous_gradients':True,'reduce_bucket_size':10000000,'allgather_bucket_size':10000000},'steps_per_print':1000000,'wall_clock_breakdown':False}
  if a.mode=='zero_cpu':conf['zero_optimization']['offload_optimizer']={'device':'cpu','pin_memory':True};conf['zero_force_ds_cpu_optimizer']=False
  (a.output/'deepspeed_config.json').write_text(json.dumps(conf,indent=2))
  engine,opt,_,_=deepspeed.initialize(model=wrapper,optimizer=opt,model_parameters=params,config=conf,dist_init_required=False)
 stop=threading.Event();peaks={'rss_GiB':0.,'gpu_process_GiB':None};nv=None
 import psutil
 proc=psutil.Process()
 try:
  import pynvml
  pynvml.nvmlInit();nv=pynvml.nvmlDeviceGetHandleByIndex(0)
 except Exception:pass
 def sample_memory():
  while not stop.is_set():
   peaks['rss_GiB']=max(peaks['rss_GiB'],proc.memory_info().rss/2**30)
   if nv is not None:
    try:
     values=[x.usedGpuMemory for x in pynvml.nvmlDeviceGetComputeRunningProcesses(nv) if x.pid==os.getpid()]
     if values:peaks['gpu_process_GiB']=max(peaks['gpu_process_GiB'] or 0,max(values)/2**30)
    except Exception:pass
   stop.wait(.2)
 monitor=threading.Thread(target=sample_memory,daemon=True);monitor.start();records=[]
 # Small deterministic parameter samples verify an actual update without copying the model.
 tracked=[(name,p) for name,p in model.named_parameters() if p.requires_grad and p.numel()>4096][:8]
 initial_samples={name:p.detach().reshape(-1)[:4096].float().cpu().clone() for name,p in tracked}
 original_step=opt.step if a.mode=='native' else opt.optimizer.step
 update_seconds=[0.]
 def timed_step(*args,**kwargs):
  start=time.perf_counter();result=original_step(*args,**kwargs);update_seconds[0]+=time.perf_counter()-start;return result
 if a.mode=='native':opt.step=timed_step
 else:opt.optimizer.step=timed_step
 for step in range(a.warmup+a.steps):
  profiler=None;torch_profiler=None
  if a.profile and step==0:
   torch_profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]);torch_profiler.__enter__()
  if a.warmup==0 and step==0:
   import cProfile
   profiler=cProfile.Profile();profiler.enable()
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();losses=[];update_seconds[0]=0.
  if engine is None:opt.zero_grad(set_to_none=True)
  for m in range(acc):
   batch=default_collate(samples[step*4+m*a.micro:step*4+(m+1)*a.micro]);torch.manual_seed(10000+step*acc+m)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss=wrapper(batch) if engine is None else engine(batch)
   assert torch.isfinite(loss);losses.append(float(loss.detach()))
   if engine is None:(loss/acc).backward()
   else:engine.backward(loss);engine.step()
  if engine is None:torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
  torch.cuda.synchronize();elapsed=time.perf_counter()-start
  if torch_profiler is not None:
   torch_profiler.__exit__(None,None,None)
   (a.output/'torch_profile.txt').write_text(torch_profiler.key_averages().table(sort_by='self_cpu_time_total',row_limit=50)+'\n'+torch_profiler.key_averages().table(sort_by='self_device_time_total',row_limit=50))
   del torch_profiler
  if profiler is not None:
   import pstats
   profiler.disable()
   with (a.output/'profile.txt').open('w') as f:pstats.Stats(profiler,stream=f).sort_stats('cumulative').print_stats(60)
  assert all(p.grad is None for p in frozen)
  if step==0:
   deltas={name:float((p.detach().reshape(-1)[:4096].float().cpu()-initial_samples[name]).abs().max()) for name,p in tracked}
   assert any(v>0 for v in deltas.values()), 'No sampled Action parameters changed'
   (a.output/'parameter_update.json').write_text(json.dumps(deltas,indent=2))
   stateopt=opt if engine is None else opt.optimizer
   states=[v for s in stateopt.state.values() for k,v in s.items() if k in ('exp_avg','exp_avg_sq')]
   assert states and all(v.dtype==torch.float32 for v in states)
   expected='cpu' if a.mode=='zero_cpu' else 'cuda';assert all(v.device.type==expected for v in states)
   (a.output/'optimizer_state.json').write_text(json.dumps({'state_tensors':len(states),'devices':list({str(v.device) for v in states}),'dtypes':list({str(v.dtype) for v in states}),'bytes':sum(v.numel()*v.element_size() for v in states)},indent=2))
  entry=dict(update=step,warmup=step<a.warmup,seconds=elapsed,loss=float(np.mean(losses)),optimizer_host_seconds=update_seconds[0],peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
  records.append(entry);(a.output/'records.json').write_text(json.dumps(records,indent=2));print(json.dumps(entry),flush=True)
 assert versions==[p._version for p in frozen]
 assert (checkpoint_calls[0]>0)==bool(a.checkpoint), 'Checkpoint flag did not match actual execution'
 stop.set();monitor.join();steady=records[a.warmup:];median=statistics.median(r['seconds'] for r in steady)
 summary=dict(mode=a.mode,micro=a.micro,accumulation=acc,checkpointing=bool(a.checkpoint),trainable_parameters=n,checkpoint_calls=checkpoint_calls[0],mean_seconds=statistics.mean(r['seconds'] for r in steady),median_seconds=median,std_seconds=statistics.pstdev(r['seconds'] for r in steady),samples_per_second=4/median,peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in steady),peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in steady),**peaks,cpu_lifetime_maxrss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,optimizer_host_timing_note='host call duration only; GPU kernels asynchronous, not comparable to CPU update wall time',torch=torch.__version__)
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
