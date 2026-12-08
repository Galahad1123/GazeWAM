"""Check an actual training clip through the released VPP2 Wan VAE, without training."""
import json
from pathlib import Path
import sys
import time

from paths import FOCUS_DATASET as ROOT, VPP2_REPO, VPP2_WEIGHTS
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(VPP2_REPO/'src'))
import torch
from focus_dataset import FocusVideoDataset
from vpp2.models.wan21_14b.wan_video_vae import WanVideoVAE
from vpp2.models.wan21_14b.helpers.io import load_state_dict


def main():
    torch.set_num_threads(4)
    ds=FocusVideoDataset(ROOT,require_complete=False)
    sample=ds[0];video=sample['video'][None].to('cuda',dtype=torch.bfloat16)
    vae=WanVideoVAE()
    path=str(VPP2_WEIGHTS/'Wan2.1-I2V-14B-480P/Wan2.1_VAE.pth')
    weights=load_state_dict(path,torch_dtype=torch.bfloat16)
    vae.load_state_dict(vae.state_dict_converter().from_civitai(weights),strict=True)
    del weights
    vae=vae.eval().requires_grad_(False).to('cuda',dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode():
        latent=vae.encode(video,device='cuda',tiled=False)
        assert latent.shape==(1,16,5,28,56) and torch.isfinite(latent).all()
        changed=video.clone();changed[:,:,1:]=0
        changed_latent=vae.encode(changed,device='cuda',tiled=False)
        first_latent_difference=(latent[:,:,:1]-changed_latent[:,:,:1]).abs().max().item()
        assert first_latent_difference==0,'Future targets leak into the first condition latent'
    torch.cuda.synchronize()
    report=dict(passed=True,video_shape=list(video.shape),latent_shape=list(latent.shape),dtype=str(latent.dtype),
                finite_latents=True,first_condition_latent_unchanged_when_future_is_replaced=first_latent_difference==0,
                seconds_two_encodes=time.perf_counter()-start,peak_allocated_GB=torch.cuda.max_memory_allocated()/1e9,
                checkpoint=path,source_task_id=sample['source_task_id'],source_demo_id=sample['source_demo_id'],
                scope='Pretrained VAE encoding and first-latent causality only; no DiT/LoRA optimizer step.')
    (ROOT/'vae_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
