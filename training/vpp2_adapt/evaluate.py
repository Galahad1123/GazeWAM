"""Configurable serial episode evaluations using the existing shared LIBERO client."""
import argparse,json,os,sys,subprocess,time,signal
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'evaluation'))
from transport import Client
from gazewam.paths import POLICY_PYTHON, SIM_PYTHON, LIBERO_ROOT
from training.vpp2_focus.run import write_json

def stop(p):
 if p and p.poll() is None:
  p.terminate()
  try:p.wait(timeout=30)
  except subprocess.TimeoutExpired:p.kill();p.wait()

def evaluate(weights,out,smoke=False,episodes=50):
 assert 1 <= episodes <= 50
 out.mkdir(parents=True,exist_ok=True);port=8127;server=client=None
 env={**os.environ,'PYTHONUNBUFFERED':'1','GAZEWAM_WRIST_MODE':'black','HF_HUB_OFFLINE':'1','MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl','OMP_NUM_THREADS':'8','OPENBLAS_NUM_THREADS':'1'}
 gpu={'sampled_peak_mib':0,'samples':0}
 with (out/'server.log').open('a') as slog,(out/'client.log').open('a') as clog:
  try:
   server=subprocess.Popen([str(POLICY_PYTHON),str(ROOT/'evaluation/server.py'),'--adapter','vpp2_adapt_adapter:Policy','--checkpoint',str(weights),'--port',str(port)],cwd=ROOT,env=env,stdout=slog,stderr=subprocess.STDOUT)
   rpc=Client(port);deadline=time.time()+1200
   while True:
    if server.poll() is not None:raise RuntimeError('Policy load failed: '+str(out/'server.log'))
    try:metadata=rpc.call('metadata');break
    except (OSError,ConnectionError):
     if time.time()>deadline:raise TimeoutError('Policy loading')
     time.sleep(2)
   assert metadata['checkpoint']==str(weights.resolve()) and metadata['model']=='vpp2'
   cmd=[str(SIM_PYTHON),str(ROOT/'evaluation/client.py'),'--model','vpp2','--wrist-mode','black','--port',str(port),'--output',str(out),'--episodes','1' if smoke else str(episodes),'--libero-root',str(LIBERO_ROOT)]
   if smoke:cmd+=['--tasks','0','--smoke-chunks','2']
   client=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=clog,stderr=subprocess.STDOUT)
   while client.poll() is None:
    if server.poll() is not None:raise RuntimeError('Policy server exited')
    try:
     lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()
     memory=sum(int(l.split(',')[1]) for l in lines if int(l.split(',')[0])==server.pid)
     gpu['sampled_peak_mib']=max(gpu['sampled_peak_mib'],memory);gpu['samples']+=1
    except Exception:pass
    rows=[json.loads(p.read_text()) for p in out.glob('task*_episode*.json')]
    write_json(out/'progress.json',dict(completed=len(rows),successes=sum(x['success'] for x in rows),gpu=gpu,updated=time.time(),server_pid=server.pid,client_pid=client.pid))
    time.sleep(5)
   if client.returncode:raise RuntimeError('Client failed: '+str(out/'client.log'))
   rows=[json.loads(p.read_text()) for p in sorted(out.glob('task*_episode*.json'))]
   if not smoke:
    assert {(r['task_id'],r['episode']) for r in rows}=={(t,e) for t in range(10) for e in range(episodes)}
    assert len(rows)==10*episodes
   result=dict(metadata=metadata,smoke=smoke,episodes=len(rows),episodes_per_task=1 if smoke else episodes,gpu_memory=gpu)
   if not smoke:
    result.update(successes=sum(x['success'] for x in rows),success_rate=sum(x['success'] for x in rows)/len(rows),per_task={str(t):sum(x['success'] for x in rows if x['task_id']==t)/episodes for t in range(10)})
    for key in ('infer_seconds','policy_seconds'):
     values=[v for x in rows for v in x[key]];result[key]=dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.quantile(values,.95)))
   write_json(out/'adapt_summary.json',result)
   if not smoke:
    from training.vpp2_adapt.summarize import summarize
    summarize(out.parent)
  finally:stop(client);stop(server)

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--episodes',type=int,default=10,choices=range(1,51));a=p.parse_args();evaluate(a.weights.resolve(),a.output.resolve(),a.smoke,a.episodes)
if __name__=='__main__':main()
