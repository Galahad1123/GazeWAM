"""Restore exact demo states for aligned two-camera diagnostic windows."""
import argparse,json,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'annotation'))
from sim_common import make_env,portable_xml
from libero.libero import benchmark
p=argparse.ArgumentParser();p.add_argument('--demo',type=int,default=45);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
reports=[]
for tid in range(10):
 dest=a.output/f'task{tid:02d}.npz'
 if dest.exists():continue
 task=benchmark.get_benchmark_dict()['libero_10']().get_task(tid)
 src=a.dataset/'source'/f'task_{tid:02d}'/f'demo_{a.demo:03d}'
 with h5py.File(a.dataset/'episodes'/f'task_{tid:02d}'/f'demo_{a.demo:03d}.h5') as f:
  n=len(f['rgb']);starts=[0,(n-65)//2,n-65];ids=np.array([np.arange(s,s+65,4) for s in starts]);unique=np.unique(ids)
  original={int(i):f['rgb'][i] for i in unique};states=f['sim_state'][unique];proprio=f['proprio'][:];boxes=f['focus_box_xyxy'][:]
 env=make_env(task,256);env.reset_from_xml_string(portable_xml((src/'model.xml').read_text()));env.sim.reset();frames={};err=0
 try:
  for i,state in zip(unique,states):
   env.sim.set_state_from_flattened(state);env.sim.forward();env._post_process()
   main=env.sim.render(camera_name='agentview',width=256,height=256)[::-1].copy()
   wrist=env.sim.render(camera_name='robot0_eye_in_hand',width=256,height=256)[::-1].copy()
   err=max(err,int(np.abs(main.astype(int)-original[int(i)].astype(int)).max()));frames[int(i)]=np.stack([main,wrist])
 finally:env.close()
 assert err==0,(tid,err)
 np.savez_compressed(dest,rgb=np.array([[frames[int(i)] for i in row] for row in ids]),starts=starts,ids=ids,proprio=proprio[starts],boxes=boxes[ids],language=task.language,source_frames=n)
 report=dict(task=tid,starts=starts,source_frames=n,rendered_frames=len(unique),main_pixel_max_error=err,source=str(src))
 (a.output/f'task{tid:02d}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
(a.output/'DONE.json').write_text(json.dumps({'tasks':10,'status':'complete'}))
