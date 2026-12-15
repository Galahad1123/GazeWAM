"""Configurable serial episode evaluations using the existing shared LIBERO client."""
import argparse,json,os,sys,subprocess,time,signal,socket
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

def evaluate(weights,out,smoke=False,episodes=50,port=8127,pair_summary=True,adapter='vpp2_adapt_adapter:Policy'):
 assert 1 <= episodes <= 50
 if adapter not in ('vpp2_adapt_adapter:Policy','vpp2_staged_adapter:Policy'):raise ValueError('Unsupported evaluation adapter')
 if not 1 <= port <= 65535:raise ValueError('Invalid evaluation port')
 # Refuse an occupied port before loading a large model or contacting another run.
 with socket.socket() as probe:probe.bind(('127.0.0.1',port))
 out.mkdir(parents=True,exist_ok=True);server=client=None
 write_json(out/'progress.json',dict(status='loading',completed=len(list(out.glob('task*_episode*.json'))),total=1 if smoke else 10*episodes,port=port,updated=time.time()))
 env={**os.environ,'PYTHONUNBUFFERED':'1','GAZEWAM_WRIST_MODE':'black','HF_HUB_OFFLINE':'1','MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl','OMP_NUM_THREADS':'8','OPENBLAS_NUM_THREADS':'1'}
 gpu={'sampled_peak_mib':0,'samples':0}
 with (out/'server.log').open('a') as slog,(out/'client.log').open('a') as clog:
  try:
   server=subprocess.Popen([str(POLICY_PYTHON),str(ROOT/'evaluation/server.py'),'--adapter',adapter,'--checkpoint',str(weights),'--port',str(port)],cwd=ROOT,env=env,stdout=slog,stderr=subprocess.STDOUT)
   rpc=Client(port);deadline=time.time()+1200
   while True:
    if server.poll() is not None:raise RuntimeError('Policy load failed: '+str(out/'server.log'))
    try:metadata=rpc.call('metadata');break
    except (OSError,ConnectionError):
     if time.time()>deadline:raise TimeoutError('Policy loading')
     time.sleep(2)
   assert metadata['checkpoint']==str(weights.resolve()) and metadata['model']=='vpp2'
   if adapter=='vpp2_staged_adapter:Policy' and metadata.get('training')!='staged':raise ValueError('Expected staged policy metadata')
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
    write_json(out/'progress.json',dict(status='running',completed=len(rows),total=1 if smoke else 10*episodes,successes=sum(x['success'] for x in rows),gpu=gpu,updated=time.time(),server_pid=server.pid,client_pid=client.pid,port=port))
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
   write_json(out/'progress.json',dict(status='complete',completed=len(rows),total=1 if smoke else 10*episodes,successes=sum(x['success'] for x in rows),gpu=gpu,updated=time.time(),port=port))
   if not smoke and pair_summary:
    from training.vpp2_adapt.summarize import summarize
    summarize(out.parent)
  except BaseException as error:
   write_json(out/'progress.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error),completed=len(list(out.glob('task*_episode*.json'))),total=1 if smoke else 10*episodes,port=port,updated=time.time()))
   raise
  finally:stop(client);stop(server)

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--episodes',type=int,default=10,choices=range(1,51));p.add_argument('--port',type=int,default=8127);p.add_argument('--no-pair-summary',action='store_true');p.add_argument('--adapter',choices=('vpp2_adapt_adapter:Policy','vpp2_staged_adapter:Policy'),default='vpp2_adapt_adapter:Policy');a=p.parse_args()
 def interrupted(signum,frame):raise KeyboardInterrupt('Evaluation terminated')
 signal.signal(signal.SIGTERM,interrupted)
 evaluate(a.weights.resolve(),a.output.resolve(),a.smoke,a.episodes,a.port,not a.no_pair_summary,a.adapter)
if __name__=='__main__':main()
