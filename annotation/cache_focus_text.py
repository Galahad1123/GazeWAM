"""Cache the ten task prompts with VPP2's released local UMT5 encoder."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from paths import ANNOTATION_ROOT as ROOT, VPP2_REPO as REPO, FOCUS_DATASET, VPP2_WEIGHTS
sys.path.insert(0,str(REPO/'src'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import torch
from vpp2.models.wan21_14b.helpers.io import load_state_dict
from vpp2.models.wan21_14b.wan_video_text_encoder import WanTextEncoder,HuggingfaceTokenizer

def main():
    start=time.perf_counter();root=FOCUS_DATASET/'text_cache';root.mkdir(parents=True,exist_ok=True)
    model=VPP2_WEIGHTS/'Wan2.1-I2V-14B-480P'
    prompts=[]
    for i in range(10):
        task=json.loads((ROOT/'pilot_v1'/f'task_{i:02d}'/'cache.json').read_text())['language']
        prompt=f"A video recorded from a robot's point of view executing the following instruction: {task}"
        path=root/f'{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan21i2v14b480p.pt'
        prompts.append((i,prompt,path))
    pending=[x for x in prompts if not x[2].exists()]
    if pending:
        print('LOADING_UMT5',flush=True)
        with torch.device('meta'):encoder=WanTextEncoder()
        weights=load_state_dict(str(model/'models_t5_umt5-xxl-enc-bf16.pth'),torch_dtype=torch.bfloat16)
        encoder.load_state_dict(weights,strict=True,assign=True);del weights
        encoder=encoder.eval().requires_grad_(False).to(device='cuda',dtype=torch.bfloat16)
        tokenizer=HuggingfaceTokenizer(name=str(model/'google/umt5-xxl'),seq_len=128,clean='whitespace')
        with torch.inference_mode():
            for tid,prompt,path in pending:
                ids,mask=tokenizer([prompt],return_mask=True,add_special_tokens=True)
                ids=ids.to('cuda');mask=mask.to(device='cuda',dtype=torch.bool)
                context=encoder(ids,mask)
                assert context.shape==(1,128,4096) and torch.isfinite(context).all()
                temp=path.with_suffix('.partial')
                torch.save(dict(context=context[0].cpu().contiguous(),mask=mask[0].cpu().contiguous()),temp)
                temp.replace(path);print('TEXT_READY',tid,flush=True)
    report=dict(prompts=10,context_shape=[128,4096],encoder=str(model),dtype='bfloat16',elapsed_s=time.perf_counter()-start,
                tasks=[dict(task_id=i,prompt=p,path=str(f.relative_to(root.parent))) for i,p,f in prompts])
    (root/'manifest.json').write_text(json.dumps(report,indent=2));print('TEXT_COMPLETE',flush=True)

if __name__=='__main__':main()
