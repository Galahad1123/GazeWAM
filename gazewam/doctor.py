"""Fast environment diagnostics. No large model load or training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from . import paths as P
from .download import digest

def check_sources():
    for name,repo in [('vpp2',P.VPP2_REPO),('libero',P.LIBERO_ROOT)]:
        pin=repo/'UPSTREAM.json'
        if not pin.exists():
            print('EXTERNAL_SOURCE',name,P.source_revision(repo));continue
        metadata=json.loads(pin.read_text())
        for item in metadata['files']:
            path=repo/item['path']
            if not path.is_file() or digest(path)!=item['sha256']:raise RuntimeError('Source mismatch: '+str(path))
        print('SOURCE_OK',name,metadata['revision'])

def probe(kind,cpu_only):
    import importlib.metadata as m
    if kind=='policy':
        sys.path.insert(0,str(P.VPP2_REPO/'src'))
        import torch
        from vpp2.models.wan21_14b.wan21 import Wan21VideoModel
        from training.vpp2_adapt import core
        from training.vpp2_focus.roi_heads import QueryHead,MaskHead
        print('POLICY',dict(python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda))
        if not cpu_only:
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: check GPU visibility and driver compatibility')
            torch.ones(1,device='cuda').add_(1);torch.cuda.synchronize()
            print('GPU',torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')
            if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported on this device')
    else:
        P.configure_libero(P.WORKSPACE/'doctor/libero_config')
        sys.path.insert(0,str(P.LIBERO_ROOT))
        import mujoco,robosuite
        from libero.libero import benchmark
        suite=benchmark.get_benchmark_dict()['libero_10']()
        assert suite.n_tasks==10
        print('SIM',dict(python=sys.version.split()[0],mujoco=m.version('mujoco'),robosuite=m.version('robosuite'),tasks=suite.n_tasks))
        if not cpu_only:
            from libero.libero.envs import OffScreenRenderEnv
            task=suite.get_task(0)
            env=OffScreenRenderEnv(bddl_file_name=str(P.LIBERO_ROOT/'libero/libero/bddl_files'/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
            try:
                obs=env.reset();assert obs['agentview_image'].shape==(256,256,3)
                print('EGL_RENDER_OK')
            finally:env.close()

def doctor(a):
    check_sources()
    for binary in ['curl','ffmpeg','ffprobe']:
        if not shutil.which(binary):raise RuntimeError('Missing system command: '+binary)
    if a.verify_assets:
        from .download import weights,libero_assets
        weights(True);libero_assets(True)
    for name,python in [('policy',P.POLICY_PYTHON),('sim',P.SIM_PYTHON)]:
        if not python.is_file():raise RuntimeError('Missing interpreter; run bootstrap: '+str(python))
        cmd=[str(python),'-m','gazewam.doctor','--probe',name]
        if a.cpu_only:cmd+=['--cpu-only']
        subprocess.run(cmd,cwd=P.ROOT,check=True)
    print('DOCTOR_PASSED; use smoke for optimizer/checkpoint/closed-loop checks')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--probe',choices=['policy','sim'],required=True);p.add_argument('--cpu-only',action='store_true');a=p.parse_args();probe(a.probe,a.cpu_only)
