"""Infer frozen Query500/Mask300/Mask500 on identical validation windows."""
import argparse,hashlib,json,sys,time,types
from pathlib import Path
import numpy as np,torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'video-prediction-policy-2/src'))
from training.vpp2_focus.lora import inject,load_adapter
from training.vpp2_focus.roi_heads import QueryHead,MaskHead
from vpp2.models.wan21_14b.wan_video_dit import rope_apply,flash_attention
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);torch.manual_seed(42)
 repo=ROOT.parent/'video-prediction-policy-2';assets=ROOT.parents[1]/'models/VPP2/checkpoints';dataset=ROOT.parents[1]/'datasets/libero10_focus_v2'
 saved=torch.load(ROOT/'results/vpp2_focus_lora_train_v1/adapter_000500.pt',map_location='cpu',weights_only=False);cfg=saved['config'];mc=OmegaConf.load(repo/'configs/libero/train_video.yaml').model
 mc.model_id=str(assets/'Wan2.1-I2V-14B-480P');mc.tokenizer_model_id=str(Path(mc.model_id)/'google/umt5-xxl');mc.dit_checkpoint_path=str(assets/'libero/video_step010000.pt')
 print('Loading LoRA500 for three frozen heads',flush=True)
 model=instantiate(mc,model_dtype=torch.bfloat16,device='cuda').eval().requires_grad_(False);inject(model.dit,cfg['rank'],cfg['alpha'],cfg['image_projections']);load_adapter(model.dit,saved['adapter']);model.requires_grad_(False);model.dit.use_gradient_checkpointing=False;model._decode_latents=lambda *args,**kw:[]
 heads={};cache={}
 for name,kind,step in [('query500','query',500),('mask300','mask',300),('mask500','mask',500)]:
  state=torch.load(ROOT/f'results/vpp2_roi_heads_train_v1/heads_{step:06d}.pt',map_location='cpu',weights_only=False);head=(QueryHead() if kind=='query' else MaskHead()).cuda().eval().requires_grad_(False);head.load_state_dict({k[len(kind)+1:]:v for k,v in state['heads'].items() if k.startswith(kind+'.')});heads[name]=head
 def capture(this,x,freqs,self_attn_mask=None):
  q=rope_apply(this.norm_q(this.q(x)),freqs,this.num_heads);k=rope_apply(this.norm_k(this.k(x)),freqs,this.num_heads);v=this.v(x);cache['kv']=(k,v);return this.o(flash_attention(q,k,v,this.num_heads,ctx_mask=self_attn_mask))
 model.dit.blocks[-1].self_attn.forward=types.MethodType(capture,model.dit.blocks[-1].self_attn)
 for demo in range(45,50):
  out=a.output/f'demo{demo:03d}';out.mkdir(exist_ok=True)
  for tid in range(10):
   with np.load(a.inputs/f'demo{demo:03d}'/f'task{tid:02d}.npz') as d:
    language=str(d['language']);rgb=d['rgb'];starts=d['starts']
   prompt=f"A video recorded from a robot's point of view executing the following instruction: {language}"
   text=torch.load(dataset/'text_cache'/f'{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan21i2v14b480p.pt',map_location='cpu',weights_only=True);context=text['context'].clone();context[~text['mask'].bool()]=0
   for wi in range(3):
    dest=out/f'task{tid:02d}_w{wi}.npz'
    if dest.exists():continue
    x=torch.tensor(rgb[wi,0,0].copy()).permute(2,0,1)[None].float()/255;x=torch.nn.functional.interpolate(x,(224,224),mode='bilinear',align_corners=False,antialias=True);x=torch.cat([x,x],-1)*2-1
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    model.infer(prompt=None,input_image=x,context=context,context_mask=torch.ones_like(text['mask'],dtype=torch.bool),num_frames=17,num_inference_steps=1,sigma_shift=3,seed=42)
    k,v=cache.pop('kv');pred={name:(head(k,v).sigmoid() if name.startswith('mask') else head(k,v))[0].cpu().numpy() for name,head in heads.items()};torch.cuda.synchronize();elapsed=time.perf_counter()-start
    np.savez_compressed(dest,**pred,start=int(starts[wi]),seconds=elapsed,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
   print(json.dumps(dict(demo=demo,task=tid,status='heads_complete')),flush=True)
if __name__=='__main__':main()
