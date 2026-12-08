"""Run with the LIBERO client Python: sensor pixels must match the dataset render convention."""
import argparse,os,sys,json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 from gazewam.paths import LIBERO_ROOT as libero, configure_libero
 root=Path(__file__).resolve().parents[2];core=libero/'libero/libero'
 import yaml
 config=a.output/'libero_config';config.mkdir(exist_ok=True)
 configure_libero(config)
 sys.path.insert(0,str(libero))
 from libero.libero import benchmark
 from libero.libero.envs import OffScreenRenderEnv
 from robosuite import macros
 task=benchmark.get_benchmark_dict()['libero_10']().get_task(0)
 env=OffScreenRenderEnv(bddl_file_name=str(core/'bddl_files'/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
 try:
  env.seed(42);obs=env.reset();raw=env.sim.render(camera_name='agentview',width=256,height=256)
  expected=raw[::-1];actual=obs['agentview_image'][::-1]
  assert np.array_equal(expected,actual),'Sensor convention differs from the training render convention'
  np.savez_compressed(a.output/'pixels.npz',raw=raw,observation=obs['agentview_image'],training_convention=expected)
  result=dict(sensor_convention=macros.IMAGE_CONVENTION,vertical_flip_exact_match=True,old_double_flip_mae=float(np.abs(obs['agentview_image'][::-1,::-1].astype(float)-expected).mean()))
  (a.output/'summary.json').write_text(json.dumps(result,indent=2));print(result)
 finally:env.close()
if __name__=='__main__':main()
