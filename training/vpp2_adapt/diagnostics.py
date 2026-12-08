"""Initial/final videos on fixed clips, explicitly labelled as training diagnostics."""
import argparse,time
from pathlib import Path
import torch
from torch.utils.data import default_collate
from .core import *
from training.vpp2_focus.run import write_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(8);saved=torch.load(a.weights,map_location='cpu',weights_only=False)
 model,video,_,_,_=build();model.eval().requires_grad_(False);model.video_expert.use_gradient_checkpointing=False
 from vpp2.utils.video_io import save_mp4
 ds=Dataset(saved['variant']);initial=a.weights.parent/'weights_000000.pt'
 checkpoints=([(initial,a.output/'initial')] if initial.exists() else [])+[(a.weights,a.output)]
 for path,out in checkpoints:
  out.mkdir(exist_ok=True);payload=torch.load(path,map_location='cpu',weights_only=False);restore_weights(model,payload);rows=[];seen=set()
  for j,episode in enumerate(ds.episodes):
   if episode['task_id'] in seen:continue
   seen.add(episode['task_id']);sample=ds[ds.offsets[j]];batch=default_collate([sample]);torch.manual_seed(42+episode['task_id'])
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    lv=float(video.training_loss(batch)[0]);la=float(model.training_loss(action_sample(batch))[0])
    for steps in [1,10]:
     began=time.time();pred=video.infer(prompt=None,input_image=sample['video'][:,0].unsqueeze(0).cuda(),context=sample['context'].unsqueeze(0),context_mask=sample['context_mask'].unsqueeze(0),num_frames=17,num_inference_steps=steps,sigma_shift=3.,seed=42+episode['task_id'])['video']
     save_mp4(pred,str(out/f'task{episode["task_id"]:02d}_{steps}step.mp4'),fps=5)
     rows.append(dict(task=episode['task_id'],demo=episode['demo_id'],steps=steps,seconds=time.time()-began,video_loss=lv,action_loss=la,split='training_diagnostic'))
  write_json(out/'summary.json',dict(step=payload['step'],variant=saved['variant'],rows=rows,held_out=False))
if __name__=='__main__':main()
