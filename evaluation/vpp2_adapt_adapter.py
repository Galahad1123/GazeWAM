"""Adapted A/B policy: no wrist pixels, one video prefill, ten action denoising steps."""
import sys,time,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.vpp2_adapt.core import build,restore_weights,context
from hydra.utils import instantiate
from vpp2.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from vpp2.libero.eval_helpers import compose_libero_camera_views
from training.vpp2_adapt.core import WEIGHTS
from wam_common import proprio,denormalize

class Policy:
 def __init__(self,checkpoint):
  torch.set_num_threads(8);self.checkpoint=str(Path(checkpoint).resolve())
  payload=torch.load(self.checkpoint,map_location='cpu',weights_only=False)
  self.variant=payload['variant'];self.step=payload['step']
  self.model,self.video,_,_,cfg=build();restore_weights(self.model,payload)
  self.model.eval().requires_grad_(False)
  self.processor=instantiate(cfg.data.train.processor).eval()
  self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(WEIGHTS/'libero/dataset_stats.json')))
  self.seed=42;self.calls=0;original=self.model.mot.prefill_video_cache
  def counted(*args,**kwargs):self.calls+=1;return original(*args,**kwargs)
  self.model.mot.prefill_video_cache=counted;self.contexts={}
 def metadata(self):
  return dict(model='vpp2',checkpoint=self.checkpoint,variant=self.variant,step=self.step,replan=10,action_horizon=32,num_inference_steps=10,video_prefills=1,wrist_mode='black',input_size=[224,224 if self.variant=='A' else 448],focus_condition='none; duplicated primary at first frame for B',image_orientation='raw MuJoCo vertically flipped; matches focus dataset')
 def reset(self,seed):self.seed=int(seed)
 @torch.no_grad()
 def infer(self,request):
  rgb=compose_libero_camera_views({'image':np.ascontiguousarray(request['observation']['agentview_image'][::-1])},concatenation='horizontal',image_shapes=[[3,224,224]],num_cameras=1,preprocess_mode='training_exact')
  if self.variant=='B':rgb=np.concatenate([rgb,rgb],axis=1)
  x=torch.as_tensor(rgb).permute(2,0,1).unsqueeze(0).cuda().to(torch.bfloat16)*(2/255.)-1
  task=request['task']
  if task not in self.contexts:self.contexts[task]=context(task)
  c,m=self.contexts[task];before=self.calls
  with torch.autocast('cuda',dtype=torch.bfloat16):
   result=self.model.infer_action(prompt=None,input_image=x,proprio=proprio(request['observation'],self.processor),context=c,context_mask=m,action_horizon=32,num_inference_steps=10,sigma_shift=5.,seed=self.seed,video_seed=self.seed+1,rand_device='cpu',num_video_frames=17)
  assert self.calls==before+1
  return denormalize(result['action'],self.processor)
