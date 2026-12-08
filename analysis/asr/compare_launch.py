"""Resumable full validation comparison: render, original signals, frozen heads, metrics."""
import subprocess,json,shutil,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];py=ROOT.parent/'video-prediction-policy-2/.venv/bin/python';inputs=ROOT/'artifacts/roi_compare_val_inputs_v1';out=ROOT/'results/roi_compare_val_v1';inputs.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
shutil.copytree(ROOT/'artifacts/asr_inputs_v1',inputs/'demo045',dirs_exist_ok=True)
# Reuse the exact original-model seed42 results for demo45.
old=ROOT/'results/vpp2_asr_ab_v1';dest=out/'signals/demo045';dest.mkdir(parents=True,exist_ok=True)
for f in old.glob('task*_s42.*'):
 if f.suffix not in ['.npz','.json'] or (dest/f.name).exists():continue
 if f.suffix=='.json':shutil.copy2(f,dest/f.name)
 else:
  with zipfile.ZipFile(f) as source, zipfile.ZipFile(dest/f.name,'w',compression=zipfile.ZIP_DEFLATED) as target:
   for name in ['raw_attention.npy','raw_B.npy']:target.writestr(name,source.read(name))
for demo in range(46,50):
 subprocess.run([str(ROOT/'.venv-client/bin/python'),'-u','analysis/asr/prepare.py','--demo',str(demo),'--dataset','../../datasets/libero10_focus_v2','--output',str(inputs/f'demo{demo:03d}')],cwd=ROOT,check=True)
subprocess.run([str(py),'-u','analysis/asr/run.py','--repo','../video-prediction-policy-2','--weights','../../models/VPP2/checkpoints','--dataset','../../datasets/libero10_focus_v2','--inputs',str(inputs),'--output',str(out/'signals'),'--demos','45','46','47','48','49','--primary-only','--compact','--resume'],cwd=ROOT,check=True)
subprocess.run([str(py),'-u','analysis/asr/compare_heads.py','--inputs',str(inputs),'--output',str(out/'heads')],cwd=ROOT,check=True)
subprocess.run([str(py),'-u','analysis/asr/compare_metrics.py','--inputs',str(inputs),'--output',str(out)],cwd=ROOT,check=True)

subprocess.run([str(py),'-u','analysis/asr/compare_audit.py'],cwd=ROOT,check=True)
