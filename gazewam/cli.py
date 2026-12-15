"""Dependency-light launcher; heavy workloads run in their dedicated environments."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from . import paths as P

ENV={**os.environ,'PYTHONPATH':str(P.ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''),
     'OMP_NUM_THREADS':os.environ.get('OMP_NUM_THREADS','8'),'OPENBLAS_NUM_THREADS':'1',
     'PYTHONUNBUFFERED':'1','MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl'}

def run(command,dry=False):
    command=list(map(str,command));print('+',shlex.join(command),flush=True)
    if not dry:subprocess.run(command,cwd=P.ROOT,env=ENV,check=True)

def bootstrap(a):
    index=os.environ.get('PIP_INDEX_URL','https://pypi.tuna.tsinghua.edu.cn/simple')
    for name,python,base,torch_index,torch_spec in [
        ('policy',P.POLICY_PYTHON,os.environ.get('POLICY_BASE_PYTHON','python3.10'),os.environ.get('TORCH_INDEX_URL','https://download.pytorch.org/whl/cu130'),['torch==2.11.0','torchvision==0.26.0']),
        ('sim',P.SIM_PYTHON,os.environ.get('SIM_BASE_PYTHON','python3.11'),'https://download.pytorch.org/whl/cpu',['torch==2.7.1'])]:
        if a.only not in ('all',name):continue
        if not python.exists():run([base,'-m','venv',python.parent.parent],a.dry_run)
        run([python,'-m','pip','install','--index-url',index,'--upgrade','pip','setuptools','wheel'],a.dry_run)
        # Only CUDA/CPU-specific PyTorch wheels use the PyTorch index.
        run([python,'-m','pip','install','--index-url',torch_index,*torch_spec],a.dry_run)
        run([python,'-m','pip','install','--index-url',index,'-r',P.ROOT/f'requirements/{name}.txt'],a.dry_run)
        run([python,'-m','pip','install','--index-url',index,'--no-deps','--no-build-isolation','-e',P.ROOT],a.dry_run)
        if name=='policy':run([python,'-m','pip','install','--no-deps','--no-build-isolation','-e',P.VPP2_REPO],a.dry_run)
        run([python,'-m','pip','check'],a.dry_run)

def prepare(a):
    sim=P.SIM_PYTHON; policy=P.POLICY_PYTHON; ann=P.ROOT/'annotation'
    stages=[(sim,'fetch_demos.py',['--workers',str(a.download_workers)]),
            (sim,'render_cache.py',['--workers',str(a.workers)]),
            (sim,'compose_focus.py',[]),(sim,'validate_batch.py',[]),
            (sim,'compose_enclosing.py',[])]
    if not a.pilot_only:
        stages += [(sim,'fetch_full_states.py',['--workers',str(a.download_workers)]),
                   (sim,'build_training_dataset.py',['--workers',str(a.workers)]),
                   (policy,'cache_focus_text.py',[]),(sim,'finalize_training_dataset.py',[]),
                   (policy,'probe_focus_vae.py',[]),(policy,'validate_focus_loader.py',[])]
    if not a.dry_run:
        P.ANNOTATION_ROOT.mkdir(parents=True,exist_ok=True)
        if not a.pilot_only:
            # Any regeneration must re-earn READY after all validations pass.
            (P.FOCUS_DATASET/'READY.json').unlink(missing_ok=True)
    for python,script,args in stages:run([python,ann/script,*args],a.dry_run)

def train(a):
    cfg=json.loads(Path(a.config).read_text()) if a.config else {}
    variant=a.variant or cfg.get('variant')
    if variant not in ('A','B'): raise ValueError('Specify --variant A/B or --config')
    if cfg.get('effective_batch',16)!=16:raise ValueError('Current adaptation uses effective batch 16')
    steps=a.steps if a.steps is not None else cfg.get('steps')
    if not steps or steps<1:raise ValueError('Specify positive --steps or a configuration with steps')
    cmd=[P.POLICY_PYTHON,'-m','training.vpp2_adapt.run','--variant',variant,
         '--micro',a.micro if a.micro is not None else cfg.get('micro',2),'--steps',steps,'--output',a.output]
    if a.resume:cmd+=['--resume',a.resume]
    run(cmd,a.dry_run)

def smoke(a):
    out=Path(a.output).resolve()
    if not a.dry_run and out.exists() and any(out.iterdir()):raise ValueError('Use an empty smoke output directory')
    run([P.SIM_PYTHON,'-m','training.vpp2_adapt.check_orientation','--output',out/'orientation'],a.dry_run)
    for v in a.variants:
        dest=out/v
        run([P.POLICY_PYTHON,'-m','training.vpp2_adapt.run','--variant',v,'--micro','1','--steps','2','--probe','--output',dest],a.dry_run)
        run([P.POLICY_PYTHON,'-m','training.vpp2_adapt.run','--variant',v,'--micro','1','--steps','3','--probe','--resume',dest/'resume.pt','--output',dest],a.dry_run)
        run([P.POLICY_PYTHON,'-m','training.vpp2_adapt.evaluate','--weights',dest/'weights_000003.pt','--output',out/f'eval_{v}','--smoke'],a.dry_run)

def main():
    # Forward Python options verbatim (argparse REMAINDER alone rejects leading -m).
    if len(sys.argv)>2 and sys.argv[1] in ('policy','sim'):
        args=sys.argv[2:]
        if args[0]=='--':args=args[1:]
        try:
            run([P.POLICY_PYTHON if sys.argv[1]=='policy' else P.SIM_PYTHON,*args])
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode if error.returncode >= 0 else 128 - error.returncode) from None
        return
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    b=s.add_parser('bootstrap');b.add_argument('--only',choices=['all','policy','sim'],default='all');b.add_argument('--dry-run',action='store_true')
    d=s.add_parser('download');d.add_argument('--only',choices=['all','weights','libero'],default='all');d.add_argument('--verify-only',action='store_true')
    d=s.add_parser('doctor');d.add_argument('--cpu-only',action='store_true');d.add_argument('--verify-assets',action='store_true')
    d=s.add_parser('paths')
    d=s.add_parser('prepare-focus');d.add_argument('--pilot-only',action='store_true');d.add_argument('--workers',type=int,default=2);d.add_argument('--download-workers',type=int,default=3);d.add_argument('--dry-run',action='store_true')
    d=s.add_parser('train');d.add_argument('--config');d.add_argument('--variant',choices=['A','B']);d.add_argument('--steps',type=int);d.add_argument('--micro',type=int,choices=[1,2,4]);d.add_argument('--output',required=True);d.add_argument('--resume');d.add_argument('--dry-run',action='store_true')
    d=s.add_parser('evaluate');d.add_argument('--weights',required=True);d.add_argument('--output',required=True);d.add_argument('--episodes',type=int,choices=range(1,51),default=10);d.add_argument('--dry-run',action='store_true')
    d=s.add_parser('smoke');d.add_argument('--output',required=True);d.add_argument('--variants',nargs='+',choices=['A','B'],default=['A','B']);d.add_argument('--dry-run',action='store_true')
    d=s.add_parser('policy');d.add_argument('args',nargs=argparse.REMAINDER)
    d=s.add_parser('sim');d.add_argument('args',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.command=='bootstrap':bootstrap(a)
    elif a.command=='paths':print(json.dumps({k:str(v) for k,v in vars(P).items() if k.isupper() and isinstance(v,Path)},indent=2))
    elif a.command=='download':
        from .download import weights,libero_assets
        if a.only in ('all','weights'):weights(a.verify_only)
        if a.only in ('all','libero'):libero_assets(a.verify_only)
    elif a.command=='prepare-focus':prepare(a)
    elif a.command=='train':train(a)
    elif a.command=='evaluate':run([P.POLICY_PYTHON,'-m','training.vpp2_adapt.evaluate','--weights',a.weights,'--output',a.output,'--episodes',a.episodes],a.dry_run)
    elif a.command=='smoke':smoke(a)
    elif a.command=='doctor':
        from .doctor import doctor
        doctor(a)
    elif a.command in ('policy','sim'):
        if not a.args:p.error('Pass Python arguments after policy/sim')
        run([P.POLICY_PYTHON if a.command=='policy' else P.SIM_PYTHON,*a.args])

if __name__=='__main__':main()
