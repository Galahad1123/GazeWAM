"""Check real LIBERO reset/render/masking without claiming policy evaluation."""
import json
import os
from pathlib import Path
import sys
import yaml
import numpy as np

root = Path('/home/hello/lizk/vlas/JEPA-DiT/third_party/LIBERO')
core = root/'libero/libero'
config = Path(__file__).resolve().parents[1]/'artifacts/libero-smoke-config'
config.mkdir(exist_ok=True)
(config/'config.yaml').write_text(yaml.safe_dump(dict(
    benchmark_root=str(core), bddl_files=str(core/'bddl_files'),
    init_states=str(core/'init_files'), assets=str(core/'assets'),
    datasets='/home/hello/lizk/datasets/libero')))
os.environ.update(LIBERO_CONFIG_PATH=str(config), MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
sys.path.insert(0,str(root))
import torch
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from client import mask_observation

suite=benchmark.get_benchmark_dict()['libero_10']()
task=suite.get_task(0)
states=torch.load(core/'init_files'/task.problem_folder/task.init_states_file,weights_only=False)
env=OffScreenRenderEnv(bddl_file_name=str(core/'bddl_files'/task.problem_folder/task.bddl_file),
                      camera_heights=256,camera_widths=256,control_freq=20)
try:
    env.seed(42)
    env.reset()
    raw=env.set_init_state(states[0])
    for _ in range(10):
        raw,*_=env.step([0,0,0,0,0,0,-1])
    obs=mask_observation(raw)
    assert obs['robot0_eye_in_hand_image'].max()==0
    assert obs['agentview_image'].shape==(256,256,3)
    np.savez(config.parent/'libero-smoke-observation.npz', **obs, task=np.asarray(task.language))
    report=dict(status='passed',init_states=len(states),shapes={k:list(v.shape) for k,v in obs.items()})
    (config.parent/'sim-smoke.json').write_text(json.dumps(report,indent=2))
    print('SIM_SMOKE_OK',report)
finally:
    env.close()
