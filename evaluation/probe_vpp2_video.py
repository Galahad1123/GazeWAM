"""Generate normal two-camera LIBERO-10 videos with matched 1/10-step seeds."""
import hashlib
import html
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path('/home/hello/lizk')
REPO = ROOT/'vlas/video-prediction-policy-2'
sys.path.insert(0, str(REPO/'src'))
from vpp2.libero.eval_helpers import compose_libero_camera_views
from vpp2.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from vpp2.utils.video_io import save_mp4

OUT = ROOT/'vlas/GazeWAM/results/vpp2_video_1_vs_10'

def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = pq.read_table(ROOT/'datasets/libero/meta/tasks.parquet').to_pandas()
    names = {int(r.task_index): name for name, r in tasks.iterrows()}
    focus_rows = [json.loads(x) for x in (ROOT/'datasets/libero10_focus_v2/episodes.jsonl').read_text().splitlines()]
    canonical = {r['language']:r['task_id'] for r in focus_rows}
    samples = {}
    for path in sorted((ROOT/'datasets/libero/data').glob('*/*.parquet')):
        pf = pq.ParquetFile(path)
        for group in range(pf.num_row_groups):
            ids = pf.read_row_group(group, columns=['task_index']).column(0).to_numpy()
            wanted = sorted(set(ids.tolist()) & set(range(10)) - samples.keys())
            if not wanted:
                continue
            table = pf.read_row_group(group)
            for tid in wanted:
                idx = int(np.flatnonzero(ids == tid)[0])
                row = table.slice(idx,1).to_pylist()[0]
                images = {}
                for key, source in [('image','observation.images.image'),('wrist_image','observation.images.image2')]:
                    images[key] = np.array(Image.open(io.BytesIO(row[source]['bytes'])).convert('RGB'))
                rgb = compose_libero_camera_views(images, concatenation='horizontal', image_shapes=[[3,224,224]]*2, num_cameras=2, preprocess_mode='training_exact')
                prompt = DEFAULT_PROMPT.format(task=names[tid])
                cache = ROOT/'datasets/libero10_focus_v2/text_cache'/f'{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan21i2v14b480p.pt'
                payload = torch.load(cache, map_location='cpu', weights_only=False)
                context = payload['context'].clone()
                context[~payload['mask'].bool()] = 0
                samples[tid] = dict(rgb=rgb, context=context, context_mask=torch.ones_like(payload['mask'],dtype=torch.bool),
                    task=names[tid], task_id=canonical[names[tid]], dataset_task_index=tid, prompt=prompt,
                    source_file=str(path), episode_index=int(row['episode_index']), frame_index=int(row['frame_index']))
        if len(samples)==10:
            break
    assert len(samples)==10
    assets = ROOT/'models/VPP2/checkpoints'
    cfg = OmegaConf.load(REPO/'configs/libero/train_video.yaml').model
    cfg.model_id = str(assets/'Wan2.1-I2V-14B-480P')
    cfg.tokenizer_model_id = str(assets/'Wan2.1-I2V-14B-480P/google/umt5-xxl')
    cfg.dit_checkpoint_path = str(assets/'libero/video_step010000.pt')
    print('Loading video model', flush=True)
    model = instantiate(cfg, model_dtype=torch.bfloat16, device='cuda').eval().requires_grad_(False)
    report = dict(checkpoint=cfg.dit_checkpoint_path, seed=42, num_frames=17, sigma_shift=3,
        input='normal primary + wrist; official training_exact resize; no focus/no mask', fps=5,
        timing='synchronized model.infer including CLIP, VAE encode/decode; excludes model load, cached text and MP4 writing; first call cold', results=[])
    for sample in sorted(samples.values(),key=lambda s:s['task_id']):
        stem = f"task_{sample['task_id']:02d}"
        rgb = sample['rgb']
        inp = Image.fromarray(rgb.clip(0,255).astype('uint8'))
        inp.save(OUT/f'{stem}_input.png')
        x = torch.from_numpy(rgb.copy()).permute(2,0,1).unsqueeze(0)*(2/255)-1
        predictions = {}
        for steps in [1,10]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                result = model.infer(prompt=None,input_image=x,num_frames=17, context=sample['context'],
                    context_mask=sample['context_mask'],num_inference_steps=steps,sigma_shift=3,seed=42,rand_device='cpu',tiled=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            frames = result['video']
            assert len(frames)==17 and all(f.size==(448,224) for f in frames)
            predictions[steps] = frames
            filename = f'{stem}_{steps}step.mp4'
            save_mp4(frames,str(OUT/filename),fps=5)
            record = {k:v for k,v in sample.items() if k not in ('rgb','context','context_mask')}
            record.update(steps=steps,seconds=elapsed,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,video=filename,cold_call=not report['results'])
            report['results'].append(record)
            (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(record),flush=True)
        combined=[]
        for a,b in zip(predictions[1],predictions[10]):
            canvas=Image.new('RGB',(1344,288),'#202020')
            draw=ImageDraw.Draw(canvas)
            draw.text((8,8),sample['task'],fill='white')
            for i,(label,frame) in enumerate([('Input (primary | wrist)',inp),('1 denoising step',a),('10 denoising steps',b)]):
                draw.text((i*448+8,35),label,fill='white');canvas.paste(frame,(i*448,64))
            combined.append(canvas)
        save_mp4(combined,str(OUT/f'{stem}_comparison.mp4'),fps=5)
        sheet=Image.new('RGB',(1344,288*4))
        for j,k in enumerate([0,5,10,16]):sheet.paste(combined[k],(0,j*288))
        sheet.save(OUT/f'{stem}_contact.jpg')
    body=['<!doctype html><meta charset="utf-8"><title>VPP2 1 vs 10 steps</title><style>body{background:#202020;color:white;font-family:sans-serif}video{width:100%;max-width:1344px}</style><h1>VPP2 LIBERO-10: normal two-camera inputs</h1><p>Input | 1 step | 10 steps. Seed 42; 17 frames; sigma shift 3. See metrics.json for timing and memory.</p>']
    for sample in sorted(samples.values(),key=lambda s:s['task_id']):
        stem=f"task_{sample['task_id']:02d}"
        body.append(f'<h2>{stem}: {html.escape(sample["task"])}</h2><video controls loop preload="metadata" src="{stem}_comparison.mp4" poster="{stem}_input.png"></video>')
    (OUT/'index.html').write_text('\n'.join(body))
    (OUT/'DONE.json').write_text(json.dumps({'tasks':10,'predictions':20,'status':'complete'}))
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
