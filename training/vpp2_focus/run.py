"""Single-GPU training, resource probe, resumable checkpoints and video validation."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
from gazewam.paths import source_revision
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .dataset import FocusVideoDataset
from .lora import inject, adapter_state, load_adapter

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temporary.replace(path)


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(s):
    torch.set_rng_state(s['torch']); torch.cuda.set_rng_state_all(s['cuda'])
    np.random.set_state(s['numpy']); random.setstate(s['python'])


def lr_factor(step, cfg):
    if step < cfg['warmup_steps']:
        return (step + 1) / max(1, cfg['warmup_steps'])
    progress = min(1., (step-cfg['warmup_steps']) / max(1,cfg['schedule_steps']-cfg['warmup_steps']))
    return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--vpp2-repo', required=True)
    p.add_argument('--weights', required=True, help='VPP2 checkpoints directory containing libero/ and Wan2.1-I2V-14B-480P/')
    p.add_argument('--dataset', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--config', default=str(ROOT/'configs/vpp2_focus/default.json'))
    p.add_argument('--mode', choices=['probe','train','validate'], default='probe')
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--micro-batch', type=int)
    p.add_argument('--accumulation', type=int)
    p.add_argument('--resume')
    p.add_argument('--adapter')
    p.add_argument('--overfit-clips', type=int, default=0)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    for key in ('micro_batch','accumulation'):
        if getattr(args,key) is not None: cfg[key] = getattr(args,key)
    if min(args.steps,cfg['micro_batch'],cfg['accumulation']) < 1: raise ValueError('Positive steps and batches required')
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out/'run.json').exists() and not args.resume:
        raise ValueError('Output already contains a run; choose a new directory or --resume')
    repo = Path(args.vpp2_repo).resolve(); weights = Path(args.weights).resolve()
    sys.path.insert(0, str(repo/'src'))
    from vpp2.utils.video_io import save_mp4
    torch.set_num_threads(4)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    train = FocusVideoDataset(args.dataset, split='train')
    val = FocusVideoDataset(args.dataset, split='val')
    checkpoint = weights/'libero/video_step010000.pt'
    commit = source_revision(str(repo))
    model_cfg = OmegaConf.load(repo/'configs/libero/train_video.yaml').model
    model_cfg.model_id = str(weights/'Wan2.1-I2V-14B-480P')
    model_cfg.tokenizer_model_id = str(Path(model_cfg.model_id)/'google/umt5-xxl')
    model_cfg.dit_checkpoint_path = str(checkpoint)
    model_cfg.video_dit_config.use_gradient_checkpointing = True
    manifest = dict(config=cfg, arguments=vars(args), vpp2_commit=commit,
        model_config=OmegaConf.to_container(model_cfg,resolve=True),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        base_checkpoint=dict(name=checkpoint.name, bytes=checkpoint.stat().st_size),
        dataset_manifest_sha256=hashlib.sha256((Path(args.dataset)/'episodes.jsonl').read_bytes()).hexdigest(),
        train_clips=len(train), val_clips=len(val), train_episodes=len(train.episodes), val_episodes=len(val.episodes))
    manifest['packages'] = {d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    manifest['implementation_sha256'] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}
    print('Loading frozen VPP2 video model', flush=True)
    start = time.perf_counter()
    model = instantiate(model_cfg, model_dtype=torch.bfloat16, device='cuda').eval().requires_grad_(False)
    names = inject(model.dit, cfg['rank'],cfg['alpha'],cfg['image_projections'])
    params = [p for p in model.parameters() if p.requires_grad]
    assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    manifest.update(injected_modules=names, trainable_parameters=sum(p.numel() for p in params),
                    load_seconds=time.perf_counter()-start)
    write_json(out/'run.json',manifest)
    print(json.dumps({k:manifest[k] for k in ('gpu','trainable_parameters','load_seconds')}),flush=True)
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:lr_factor(s,cfg))
    sampler_rng = torch.Generator().manual_seed(cfg['seed'])
    start_step = 0
    adapter_step = 0
    if args.adapter:
        saved = torch.load(args.adapter,map_location='cpu',weights_only=False)
        if saved['config']['rank'] != cfg['rank'] or saved['config']['alpha'] != cfg['alpha']:
            raise ValueError('Adapter rank/alpha mismatch')
        load_adapter(model.dit,saved['adapter'])
        adapter_step = saved['step']
    if args.resume:
        saved = torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved['config'] != cfg: raise ValueError('Resume requires identical training configuration')
        for key in ('vpp2_commit','base_checkpoint','dataset_manifest_sha256'):
            if saved['provenance'][key] != manifest[key]:
                raise ValueError('Resume provenance mismatch: '+key)
        load_adapter(model.dit,saved['adapter']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); restore_rng(saved['rng'])
        sampler_rng.set_state(saved['sampler_rng']); start_step = saved['step']
        if start_step >= args.steps: raise ValueError('--steps must exceed the saved optimizer step')

    def save(step):
        before = time.perf_counter()
        payload = dict(adapter=adapter_state(model.dit),config=cfg,step=step,
                       provenance=manifest)
        torch.save(payload,out/f'adapter_{step:06d}.pt')
        payload.update(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                       rng=rng_state(),sampler_rng=sampler_rng.get_state())
        tmp = out/'resume.tmp'; torch.save(payload,tmp); tmp.replace(out/'resume.pt')
        write_json(out/'checkpoint_timing.json',dict(step=step,seconds=time.perf_counter()-before,
            adapter_bytes=(out/f'adapter_{step:06d}.pt').stat().st_size,
            resume_bytes=(out/'resume.pt').stat().st_size))
        return out/f'adapter_{step:06d}.pt'

    def evaluate(step, limit=10):
        # Validation must not consume training RNG or leave DiT in eval mode.
        state = rng_state(); records=[]; seen=set(); eval_start=time.perf_counter()
        try:
            for i,row in enumerate(val.episodes):
                if row['task_id'] in seen: continue
                seen.add(row['task_id'])
                sample = val[val.offsets[i]]
                stem=f'step{step:06d}_task{row["task_id"]:02d}'
                from PIL import Image
                truth=[Image.fromarray(((f.permute(1,2,0).numpy()+1)*127.5).clip(0,255).astype('uint8')) for f in sample['video'].permute(1,0,2,3)]
                save_mp4(truth,str(out/f'{stem}_target.mp4'),fps=5)
                for count in cfg['inference_steps']:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); before=time.perf_counter()
                    result=model.infer(prompt=None,input_image=sample['video'][:,0],num_frames=17,
                        context=sample['context'],context_mask=sample['context_mask'],
                        num_inference_steps=count,sigma_shift=cfg['sigma_shift'],seed=cfg['seed'])
                    torch.cuda.synchronize()
                    records.append(dict(task=row['task_id'],steps=count,seconds=time.perf_counter()-before,
                        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30))
                    save_mp4(result['video'],str(out/f'{stem}_{count}step.mp4'),fps=5)
                if len(seen)>=limit: break
        finally:
            restore_rng(state); model.dit.train()
        write_json(out/f'validation_{step:06d}.json',records)
        write_json(out/f'validation_timing_{step:06d}.json',dict(seconds=time.perf_counter()-eval_start,tasks=len(seen)))
        return records

    if args.mode=='validate':
        evaluate(adapter_step if args.adapter else start_step); return
    records=[]
    # Draw a whole optimizer batch per step. No prefetch crosses checkpoint boundaries,
    # so RNG restoration reproduces exactly the next batch on resume.
    workers=cfg['workers']
    loader = DataLoader(train,batch_size=cfg['micro_batch'],num_workers=workers,
                        persistent_workers=workers>0,pin_memory=True,
                        generator=torch.Generator().manual_seed(cfg['seed']))
    frozen = [(n,p) for n,p in model.named_parameters() if not p.requires_grad]
    frozen_probe={n:p.detach().flatten()[::max(1,p.numel()//16)].clone() for n,p in frozen}
    for step in range(start_step,args.steps):
        model.dit.train(); optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); before=time.perf_counter()
        count=cfg['micro_batch']*cfg['accumulation']
        if args.overfit_clips:
            pool=torch.linspace(0,len(train)-1,args.overfit_clips).long()
            indices=pool[torch.randint(len(pool),(count,),generator=sampler_rng)].tolist()
        else: indices=torch.randint(len(train),(count,),generator=sampler_rng).tolist()
        # Replace the mutable batch-sampler list, keeping worker processes alive.
        loader.batch_sampler.sampler = indices
        total=0.
        for batch in loader:
            loss,_ = model.training_loss(batch)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            (loss/cfg['accumulation']).backward(); total+=loss.item()/cfg['accumulation']
        grad=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        if not float(grad)>0: raise RuntimeError('Zero LoRA gradient')
        optimizer.step(); scheduler.step()
        if any(p.grad is not None for _,p in frozen): raise RuntimeError('Frozen parameter received gradients')
        torch.cuda.synchronize()
        record=dict(step=step+1,loss=total,grad_norm=float(grad),lr=optimizer.param_groups[0]['lr'],
            seconds=time.perf_counter()-before,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        records.append(record); print(json.dumps(record),flush=True)
        with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if args.mode=='train' and (step+1)%cfg['save_every']==0: save(step+1)
        if args.mode=='train' and (step+1)%cfg['eval_every']==0: evaluate(step+1)
    for n,p in frozen:
        if not torch.equal(frozen_probe[n],p.detach().flatten()[::max(1,p.numel()//16)]):
            raise RuntimeError('Frozen base weight changed: '+n)
    path=save(args.steps)
    # A destructive adapter reset followed by reload verifies serialization on the actual model.
    expected=adapter_state(model.dit)
    with torch.no_grad():
        for p in params:p.zero_()
    load_adapter(model.dit,torch.load(path,map_location='cpu',weights_only=False)['adapter'])
    assert all(torch.equal(expected[n],v) for n,v in adapter_state(model.dit).items())
    del expected
    steady=records[1:] or records
    seconds=statistics.median(r['seconds'] for r in steady)
    summary=dict(status='passed',mode=args.mode,optimizer_steps=len(records),
        effective_batch=cfg['micro_batch']*cfg['accumulation'],median_step_seconds=seconds,
        estimated_2000_steps_hours=seconds*2000/3600,
        estimate_excludes='loading, validation and checkpoint writing',
        peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in records),
        peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in records),
        frozen_parameter_checks='all gradients absent; sampled base values unchanged',
        adapter_reload_exact=True)
    if args.mode=='probe': evaluate(args.steps,limit=1)
    write_json(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
