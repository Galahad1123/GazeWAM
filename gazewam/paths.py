"""Shared paths. Shell config supplies overrides; importing creates no files."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
def configured(name, default):
    # Do not resolve interpreter symlinks: that would escape the virtualenv.
    return Path(os.path.abspath(os.path.expanduser(os.path.expandvars(os.environ.get(name, str(default))))))

WORKSPACE = configured('GAZEWAM_WORKSPACE', ROOT / 'workspace')
VPP2_REPO = configured('VPP2_REPO', ROOT / 'third_party/vpp2')
LIBERO_ROOT = configured('LIBERO_ROOT', ROOT / 'third_party/libero')
LIBERO_ASSETS = configured('LIBERO_ASSETS', WORKSPACE / 'assets/libero')
VPP2_WEIGHTS = configured('VPP2_WEIGHTS', WORKSPACE / 'models/VPP2/checkpoints')
FOCUS_DATASET = configured('FOCUS_DATASET', WORKSPACE / 'datasets/libero10_focus_v2')
LIBERO_DATASET = configured('LIBERO_DATASET', WORKSPACE / 'datasets/libero')
ANNOTATION_ROOT = configured('GAZEWAM_ANNOTATION_ROOT', WORKSPACE / 'annotation')
RESULTS_ROOT = configured('GAZEWAM_RESULTS', WORKSPACE / 'results')
POLICY_PYTHON = configured('POLICY_PYTHON', ROOT / '.venv-policy/bin/python')
SIM_PYTHON = configured('SIM_PYTHON', ROOT / '.venv-sim/bin/python')

def source_revision(repo):
    repo = Path(repo)
    pin = repo / 'UPSTREAM.json'
    if pin.exists():
        return json.loads(pin.read_text())['revision']
    return subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()

def ensure_libero_assets(libero_root=None):
    # Upstream arena XML helpers resolve assets relative to the source package,
    # even when config.yaml supplies an external asset path.
    link = Path(libero_root or LIBERO_ROOT) / 'libero/libero/assets'
    if not LIBERO_ASSETS.is_dir():
        return link
    if link.is_symlink():
        if link.resolve() != LIBERO_ASSETS.resolve():
            raise RuntimeError('LIBERO asset link points elsewhere: ' + str(link))
    elif link.exists() and link.resolve() != LIBERO_ASSETS.resolve():
        raise RuntimeError('LIBERO already has a real assets directory; set LIBERO_ASSETS to it: ' + str(link))
    elif not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(LIBERO_ASSETS, target_is_directory=True)
    return LIBERO_ASSETS

def configure_libero(directory):
    """Generate isolated LIBERO configuration before importing the benchmark."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    core = LIBERO_ROOT / 'libero/libero'
    assets = ensure_libero_assets()
    # JSON is valid YAML; avoid requiring PyYAML in the bootstrap interpreter.
    data = dict(benchmark_root=str(core), bddl_files=str(core/'bddl_files'),
                init_states=str(core/'init_files'), assets=str(assets), datasets=str(LIBERO_DATASET))
    path = directory / 'config.yaml'
    temporary = directory / f'config.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(data, indent=2)); temporary.replace(path)
    os.environ['LIBERO_CONFIG_PATH'] = str(directory)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    return data
