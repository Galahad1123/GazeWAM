"""Shared original VPP2 backbone: video LoRA supervision + detached first-pass action KV."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from training.vpp2_focus.dataset import FocusVideoDataset
from training.vpp2_focus.lora import inject,adapter_state,load_adapter
ROOT=Path(__file__).resolve().parents[2]
from gazewam.paths import VPP2_REPO as REPO, VPP2_WEIGHTS as WEIGHTS, FOCUS_DATASET as DATA
sys.path.insert(0,str(REPO/'src'))

class Dataset(FocusVideoDataset):
    def __init__(self,variant,probe=False):
        super().__init__(DATA,split='all',eligible_only=False,require_complete=not probe)
        if not probe: assert len(self.episodes)==500
        self.variant=variant
    def __getitem__(self,index):
        s=super().__getitem__(index)
        if self.variant=='A':s['video']=s['video'][...,:224].contiguous()
        return {k:s[k] for k in ('video','video_num_frames','action','proprio','context','context_mask','image_is_pad','action_is_pad','proprio_is_pad')}

def sample_order(ds,count):
    rng=np.random.default_rng(42);result=[]
    while len(result)<count:
        for episode in rng.permutation(len(ds.episodes)):
            result.append(int(rng.integers(ds.offsets[episode],ds.offsets[episode+1])))
            if len(result)==count:break
    return result

def build():
    from vpp2.models.wan21_14b.wan21 import Wan21VideoModel
    cfg=OmegaConf.load(REPO/'configs/libero/train_action.yaml')
    cfg.model.model_id=str(WEIGHTS/'Wan2.1-I2V-14B-480P')
    cfg.model.tokenizer_model_id=str(Path(cfg.model.model_id)/'google/umt5-xxl')
    cfg.model.dit_checkpoint_path=str(WEIGHTS/'libero/video_step010000.pt')
    cfg.model.skip_dit_load_from_pretrain=True;cfg.model.action_dit_pretrained_path=None
    cfg.model.load_text_encoder=False;cfg.model.tokenizer_max_len=128
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    model.load_checkpoint(str(WEIGHTS/'libero/action_step030000.pt'),video_checkpoint_override=cfg.model.dit_checkpoint_path)
    model.to('cuda').eval().requires_grad_(False);model.set_train_mode('action_only')
    video=Wan21VideoModel(dit=model.video_expert,vae=model.vae,clip_encoder=model.clip_encoder,device='cuda',torch_dtype=torch.bfloat16)
    inject(model.video_expert,16,16,True)
    vp=[p for n,p in model.video_expert.named_parameters() if 'lora_' in n]
    for module in (model.action_expert,model.proprio_encoder):module.float().requires_grad_(True)
    ap=list(model.action_expert.parameters())+list(model.proprio_encoder.parameters())
    training_mode(model)
    return model,video,vp,ap,cfg

def training_mode(model):
    # Root stays eval to retain the official first-pass no_grad video-cache path.
    model.eval();model.mot.training=True
    model.action_expert.train();model.proprio_encoder.train();model.video_expert.train()
    model.video_expert.use_gradient_checkpointing=True
    model.action_expert.use_gradient_checkpointing=True;model.mot.mot_checkpoint_mixed_attn=True

def action_sample(batch):
    keys=('video','video_num_frames','action','proprio','context','context_mask','image_is_pad','action_is_pad','proprio_is_pad')
    s={k:batch[k] for k in keys}
    s['video']=s['video'][:,:,:1].contiguous();s['image_is_pad']=s['image_is_pad'][:,:1]
    return s

def cpu_state(module):return {n:v.detach().cpu().clone() for n,v in module.state_dict().items()}

def weights(model,variant,step):
    return dict(format='gazewam_vpp2_adapt_v1',variant=variant,step=step,
        video_lora=adapter_state(model.video_expert),action=cpu_state(model.action_expert),proprio=cpu_state(model.proprio_encoder))

def restore_weights(model,payload):
    assert payload['format']=='gazewam_vpp2_adapt_v1'
    load_adapter(model.video_expert,payload['video_lora'])
    model.action_expert.load_state_dict(payload['action']);model.proprio_encoder.load_state_dict(payload['proprio'])

def context(task):
    prompt="A video recorded from a robot's point of view executing the following instruction: "+task
    p=DATA/'text_cache'/f'{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan21i2v14b480p.pt'
    s=torch.load(p,map_location='cpu',weights_only=True);c=s['context'].clone();c[~s['mask'].bool()]=0
    return c.unsqueeze(0),torch.ones_like(s['mask'],dtype=torch.bool).unsqueeze(0)
