"""Run original-model diagnostics followed by RGB overlays, resumably."""
import json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
py=root.parent/'video-prediction-policy-2/.venv/bin/python'
cmd=[str(py),'-u','analysis/asr/run.py','--repo','../video-prediction-policy-2','--weights','../../models/VPP2/checkpoints','--dataset','../../datasets/libero10_focus_v2','--inputs','artifacts/asr_inputs_v1','--output','results/vpp2_asr_ab_v1','--resume']
subprocess.run(cmd,cwd=root,check=True)
subprocess.run([str(py),'-u','analysis/asr/visualize.py','--repo','../video-prediction-policy-2','--inputs','artifacts/asr_inputs_v1','--output','results/vpp2_asr_ab_v1'],cwd=root,check=True)

subprocess.run([str(py),'-u','analysis/asr/audit.py'],cwd=root,check=True)
