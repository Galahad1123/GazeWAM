"""Resumable sequential A/B preflight, equal-update training, then full LIBERO evaluation."""
import os,sys,json,time,subprocess,fcntl,signal,traceback,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from training.vpp2_focus.run import write_json
from gazewam.paths import POLICY_PYTHON as PYTHON, SIM_PYTHON, RESULTS_ROOT
OUT=Path(os.environ.get('GAZEWAM_QUEUE_OUTPUT',RESULTS_ROOT/'vpp2_adapt_full500_v1'))
ENV={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'8','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'}
child=None

def stop_child():
 global child
 if child is not None and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()

def run(args,log,deadline=float('inf'),python=PYTHON):
 global child
 with log.open('a') as f:
  child=subprocess.Popen([str(python),*args],cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  write_json(OUT/'child.json',dict(pid=child.pid,args=args,log=str(log),started=time.time()))
  while child.poll() is None:
   if log.parent.name.startswith('probe_') and (log.parent/'status.json').exists():
    record=json.loads((log.parent/'status.json').read_text())
    if record['peak_reserved_GiB']>65.5:
     write_json(log.parent/'RESOURCE_REJECTED.json',dict(reason='reserved peak exceeds 65.5 GiB safety threshold',observed=record));stop_child();return False
   if time.time()>=deadline:stop_child();return False
   time.sleep(5)
  return child.returncode==0

def train(variant,micro,steps,dest,deadline,probe=False):
 if (dest/'RESOURCE_REJECTED.json').exists():return None
 if (dest/'summary.json').exists():return json.loads((dest/'summary.json').read_text())
 dest.mkdir(parents=True,exist_ok=True)
 args=['-m','training.vpp2_adapt.run','--variant',variant,'--micro',str(micro),'--steps',str(steps),'--output',str(dest),'--deadline',str(deadline)]
 if probe:args+=['--probe']
 else:
  resume=dest/'resume.pt'
  if not resume.exists():resume=dest/'resume_previous.pt'
  if resume.exists():args+=['--resume',str(resume)]
  elif any(dest.glob('weights_*.pt')):raise RuntimeError('Existing paired weights but no complete resume; refusing silent restart: '+str(dest))
 okay=run(args,dest/'run.log',deadline)
 if not okay:
  if (dest/'RESOURCE_REJECTED.json').exists():return None
  message=(dest/'run.log').read_text()[-6000:]
  write_json(dest/'FAILED.json',dict(error=message,time=time.time()))
  if 'out of memory' in message.lower():return None
  # A wall-clock stop can still leave valid paired snapshots.
  if time.time()>=deadline:return None
  raise RuntimeError(str(dest)+': '+message[-1200:])
 return json.loads((dest/'summary.json').read_text())

def snapshots(variant):
 return {int(p.stem.split('_')[-1]):p for p in (OUT/variant).glob('weights_*.pt')}

def status(phase,**kwargs):
 write_json(OUT/'queue_status.json',dict(phase=phase,updated=time.time(),pid=os.getpid(),**kwargs));print(phase,kwargs,flush=True)

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 lock=(OUT/'queue.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:print('Another adaptation queue already owns the GPU lock',flush=True);return
 budget_path=OUT/'budget.json'
 if not budget_path.exists():write_json(budget_path,dict(started_at=time.time(),training_deadline=time.time()+43200,evaluation_excluded=True))
 budget=json.loads(budget_path.read_text());deadline=budget['training_deadline']
 orientation=OUT/'orientation_check';orientation.mkdir(exist_ok=True)
 if not (orientation/'summary.json').exists():
  if not run(['-m','training.vpp2_adapt.check_orientation','--output',str(orientation)],orientation/'run.log',deadline,python=SIM_PYTHON):raise RuntimeError('Camera orientation preflight failed')
 assert json.loads((orientation/'summary.json').read_text())['vertical_flip_exact_match']
 plan_path=OUT/'training_plan.json'
 if not plan_path.exists():
  chosen=None
  for micro in [4,2,1]:
   probes={}
   for v in ['A','B']:
    status('preflight',variant=v,micro=micro,training_deadline=deadline)
    r=train(v,micro,15,OUT/f'probe_{v}_b{micro}',deadline,True)
    if r is None or r['peak_reserved_GiB']>65.5:break
    probes[v]=r
   if len(probes)==2:chosen=micro;break
  if chosen is None:raise RuntimeError('No micro batch passed the required headroom and correctness checks')
  for v in ['A','B']:
   smoke=OUT/f'smoke_closed_loop_{v}_b{chosen}';smoke.mkdir(exist_ok=True)
   if not (smoke/'adapt_summary.json').exists():
    status('closed_loop_preflight',variant=v,micro=chosen)
    if not run(['-m','training.vpp2_adapt.evaluate','--weights',probes[v]['weights'],'--output',str(smoke),'--smoke'],smoke/'controller.log',deadline):raise RuntimeError('Closed-loop preflight failed for '+v)
  # Original snapshots are ~4 GiB; use measured full-save cost conservatively for every 25 steps.
  costs={v:1.15*r['p90_seconds']+r['save_seconds']/25 for v,r in probes.items()}
  available=deadline-time.time()-1800-sum(r['load_seconds'] for r in probes.values())
  target=int(available/sum(costs.values())//25)*25
  if target<50:raise RuntimeError('Budget cannot guarantee coverage of all 500 trajectories in both experiments')
  a_deadline=deadline-(target*costs['B']+probes['B']['load_seconds']+900)
  plan=dict(micro=chosen,effective_batch=16,target_steps=target,estimated_seconds_per_update=costs,probes=probes,A_deadline=a_deadline,training_deadline=deadline,episodes=500,closed_loop_episodes_per_model=500,max_control_steps=700)
  write_json(plan_path,plan)
 else:plan=json.loads(plan_path.read_text())
 failures={}
 for v in ['A','B']:
  target=plan['target_steps']
  if v=='B':
   a_steps=snapshots('A')
   if not a_steps:status('training_failed_no_A_checkpoint');return
   target=min(target,max(a_steps))
  if time.time()>=deadline:break
  status('training',variant=v,target_steps=target,micro=plan['micro'],training_deadline=deadline)
  try:
   result=train(v,plan['micro'],target,OUT/v,plan['A_deadline'] if v=='A' else deadline)
   if result is None:failures[v]='Training ended without a successful summary; inspect run.log and FAILED.json'
  except Exception as e:failures[v]=repr(e);traceback.print_exc()
 common=sorted(set(snapshots('A'))&set(snapshots('B')))
 common=[x for x in common if x*16>=500]
 if not common:raise RuntimeError('No valid equal-training checkpoint with full trajectory coverage; '+str(failures))
 k=common[-1];write_json(OUT/'comparison_checkpoint.json',dict(step=k,samples=k*16,episodes=500,failures=failures,weights={v:str(snapshots(v)[k]) for v in ['A','B']}))
 # All evaluation below is deliberately outside the 12-hour training budget.
 evaluation_plan_path=OUT/'evaluation_plan.json'
 evaluation_plan=json.loads(evaluation_plan_path.read_text()) if evaluation_plan_path.exists() else dict(episodes_per_task=50,output_subdir='.')
 eval_episodes=int(evaluation_plan['episodes_per_task']);assert 1<=eval_episodes<=50
 eval_root=OUT/evaluation_plan['output_subdir'];eval_root.mkdir(parents=True,exist_ok=True)
 for v in ['A','B']:
  weights=snapshots(v)[k]
  for kind in ['diagnostics','closed_loop']:
   dest=(eval_root if kind=='closed_loop' else OUT)/f'{kind}_{v}'
   if (dest/'DONE.json').exists():continue
   dest.mkdir(exist_ok=True);status('evaluating',variant=v,kind=kind,common_step=k,episodes_per_task=eval_episodes,evaluation_root=str(eval_root),training_completed_at=time.time())
   if kind=='diagnostics':args=['-m','training.vpp2_adapt.diagnostics','--weights',str(weights),'--output',str(dest)]
   else:args=['-m','training.vpp2_adapt.evaluate','--weights',str(weights),'--output',str(dest),'--episodes',str(eval_episodes)]
   if not run(args,dest/'controller.log'):
    failures[f'{kind}_{v}']='See '+str(dest/'controller.log');continue
   write_json(dest/'DONE.json',dict(completed=time.time(),step=k))
 status('complete' if not failures else 'completed_with_errors',common_step=k,failures=failures)
 write_json(OUT/'DONE.json',dict(completed=time.time(),common_step=k,failures=failures))

if __name__=='__main__':
 def interrupted(*args):raise KeyboardInterrupt()
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 try:main()
 except BaseException as e:
  status('stopped_with_error',error=repr(e));traceback.print_exc();raise
 finally:stop_child()
