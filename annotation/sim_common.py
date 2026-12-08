"""Isolated LIBERO configuration and portable demonstration XML loading."""
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from paths import ANNOTATION_ROOT as ROOT, LIBERO_ROOT as LIBERO, LIBERO_ASSETS, configure_libero
CORE = LIBERO/'libero/libero'
CONFIG = ROOT/'libero_config'
configure_libero(CONFIG)
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, str(LIBERO))


def portable_xml(xml):
    import robosuite
    tree = ET.fromstring(xml)
    for e in tree.iter():
        f = e.get('file')
        if f is None: continue
        parts = f.split('/')
        if 'robosuite' in parts:
            i = max(i for i,p in enumerate(parts) if p == 'robosuite')
            path = Path(robosuite.__file__).parent.joinpath(*parts[i+1:])
        elif 'assets' in parts:
            i = max(i for i,p in enumerate(parts) if p == 'assets')
            asset_root = LIBERO_ASSETS if LIBERO_ASSETS.is_dir() else CORE/'assets'
            path = asset_root.joinpath(*parts[i+1:])
        else:
            path = Path(f)
        if not path.exists(): raise FileNotFoundError(path)
        e.set('file', str(path))
    return ET.tostring(tree, encoding='unicode')


def make_env(task, size=256):
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(
        bddl_file_name=str(CORE/'bddl_files'/task.problem_folder/task.bddl_file),
        camera_names=['agentview'], camera_heights=size, camera_widths=size,
        use_camera_obs=False, control_freq=20)
    env.seed(42)
    env.reset()
    return env
