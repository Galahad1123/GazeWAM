"""Separate Accelerate/DDP trainer: Video LoRA + full Action/proprio, detached KV.

One full backbone replica per GPU. Only trainable parameters are DDP-wrapped.
The original single-GPU run.py and official source snapshots remain unchanged.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import default_collate
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin, InitProcessGroupKwargs

from gazewam import paths as P
from gazewam.check_joint_training import audit_trainability
from training.vpp2_focus.run import write_json, lr_factor
from .distributed_utils import (LossModule, accumulation_steps, local_indices, backward_micro,
                                detached_cache, cpu_tree, rng_state, restore_rng, validate_resume)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=('A', 'B'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--micro', type=int, default=1, help='Samples per GPU per forward; any positive divisor of global_batch/world_size')
    p.add_argument('--global-batch', type=int, default=16)
    p.add_argument('--steps', type=int, default=475, help='Total optimizer steps, including already completed steps when resuming')
    p.add_argument('--expected-world-size', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--schedule-steps', type=int, default=2000)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--resume-every', type=int, default=100)
    p.add_argument('--resume', type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--probe', action='store_true', help='At least two updates plus checkpoint reload and action inference')
    group.add_argument('--capacity-only', action='store_true', help='Real optimizer steps without checkpoints/inference; for batch search only')
    return p


def gathered_objects(value, accelerator):
    if accelerator.num_processes == 1: return [value]
    result = [None] * accelerator.num_processes
    dist.all_gather_object(result, value)
    return result


def check_synced(parameters, accelerator):
    # Small per-tensor sample, rather than an extra full-model all-gather.
    fingerprint = torch.cat([p.detach().flatten()[:8] for p in parameters])
    all_values = accelerator.gather(fingerprint).view(accelerator.num_processes, -1)
    if not all(torch.equal(all_values[0], v) for v in all_values):
        raise RuntimeError('Trainable parameter samples diverged across ranks')


def optimizer_state_check(optimizers):
    for optimizer in optimizers:
        states = list(optimizer.state.values())
        if not states: raise RuntimeError('Optimizer states were not initialized')
        for state in states:
            for key in ('exp_avg', 'exp_avg_sq'):
                value = state[key]
                if value.dtype != torch.float32 or value.device.type != 'cuda':
                    raise RuntimeError('AdamW states must remain FP32 on CUDA')


def run(args, accelerator):
    from .core import build, Dataset, sample_order, action_sample, training_mode, weights, restore_weights
    if accelerator.device.type != 'cuda': raise RuntimeError('Real VPP2 training requires a CUDA device')
    if accelerator.num_processes != args.expected_world_size:
        raise ValueError('Unexpected world size; use scripts/train_distributed.sh')
    if str(accelerator.distributed_type).split('.')[-1] not in ('NO', 'MULTI_GPU'):
        raise ValueError('This entrypoint supports single GPU and DDP, not FSDP/DeepSpeed')
    # Single-process Accelerate may return unindexed torch.device('cuda').
    device = torch.device('cuda', accelerator.local_process_index)
    torch.cuda.set_device(device)
    out = args.output.resolve()
    if accelerator.is_main_process:
        if args.resume:
            if args.resume.resolve().parent != out: raise ValueError('Resume checkpoint must belong to output directory')
        elif out.exists() and any(out.iterdir()):
            raise ValueError('Use an empty output directory; use --resume to continue an existing run')
        out.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    args._owns_output = True
    acc = accumulation_steps(args.global_batch, args.micro, accelerator.num_processes)
    torch.set_num_threads(8)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    ds = Dataset(args.variant, probe=False)  # Always require the real READY dataset.
    order = sample_order(ds, args.steps * args.global_batch)
    recipe = dict(variant=args.variant, micro=args.micro, global_batch=args.global_batch,
                  world_size=accelerator.num_processes, accumulation=acc, lr=args.lr,
                  warmup=args.warmup, schedule_steps=args.schedule_steps, seed=42,
                  video_rank=16, video_alpha=16, detached_action_kv=True,
                  dataset_sha256=hashlib.sha256((P.FOCUS_DATASET/'episodes.jsonl').read_bytes()).hexdigest(),
                  weights_manifest_sha256=hashlib.sha256((P.ROOT/'manifests/vpp2_weights.json').read_bytes()).hexdigest(),
                  torch=torch.__version__, implementation_sha256={
                      p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      (Path(__file__), Path(__file__).with_name('distributed_utils.py'), Path(__file__).with_name('core.py'))})
    print(f'RANK {accelerator.process_index} device={device} loading {args.variant}', flush=True)
    load_start = time.monotonic()
    model, video, vp, ap, _ = build()
    audit = audit_trainability(model, vp, ap)
    if any(p.device != device for p in vp + ap): raise RuntimeError('Model loaded on the wrong rank device')
    # Two distinct forward calls / graphs; Action must never touch the Video gradients.
    video_module = LossModule(vp, lambda batch: video.training_loss(batch)[0])
    action_module = LossModule(ap, lambda batch: model.training_loss(action_sample(batch))[0])
    optimizers = [torch.optim.AdamW(vp, lr=args.lr, betas=(.9, .999), weight_decay=.01, foreach=True),
                  torch.optim.AdamW(ap, lr=args.lr, betas=(.9, .95), weight_decay=.01, foreach=True)]
    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, dict(warmup_steps=args.warmup, schedule_steps=args.schedule_steps))) for opt in optimizers]
    start_step = 0
    rank_rng = None
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False, mmap=True)
        validate_resume(saved, recipe)
        start_step = saved['step']
        if args.steps <= start_step: raise ValueError('--steps must exceed the saved step')
        restore_weights(model, saved)
        for opt, state in zip(optimizers, saved['optimizers']): opt.load_state_dict(state)
        for scheduler, state in zip(schedulers, saved['schedulers']): scheduler.load_state_dict(state)
        rank_rng = saved['rank_rng'][accelerator.process_index]
        del saved
    video_module, action_module, opt_video, opt_action = accelerator.prepare(video_module, action_module, *optimizers)
    optimizers = [opt_video, opt_action]
    if rank_rng is not None: restore_rng(rank_rng, device)
    if accelerator.is_main_process:
        write_json(out/'samples.json', order)
        write_json(out/'run.json', dict(recipe=recipe, target_steps=args.steps, resume=str(args.resume) if args.resume else None,
                   probe=args.probe, capacity_only=args.capacity_only, episodes=len(ds.episodes), old_val_in_training=True))
    if accelerator.is_main_process:
        write_json(out/'status.json', dict(status='running', start_step=start_step, target_steps=args.steps))
    check_synced(vp + ap, accelerator)
    load_seconds = time.monotonic() - load_start
    frozen = [p for p in model.parameters() if not p.requires_grad]
    frozen_versions = [p._version for p in frozen]
    before_video = [p.detach().flatten()[:64].clone() for p in vp]
    before_action = [p.detach().flatten()[:64].clone() for p in ap]
    cache_calls = [0]
    original_cache = model.mot.prefill_video_cache
    def checked_cache(*a, **kw):
        result = original_cache(*a, **kw)
        cache_calls[0] += 1
        detached_cache(result)
        return result
    model.mot.prefill_video_cache = checked_cache
    hardware = dict(rank=accelerator.process_index, hostname=socket.gethostname(), device=str(device),
                    gpu=torch.cuda.get_device_name(), total_gib=torch.cuda.get_device_properties(device).total_memory/2**30,
                    cuda=torch.version.cuda, visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    all_hardware = gathered_objects(hardware, accelerator)
    if accelerator.is_main_process:
        write_json(out/'environment.json', dict(hardware=all_hardware, trainability=audit, policy_python=str(P.POLICY_PYTHON)))
        print('TRAINABILITY', json.dumps(audit), flush=True)
    records = []
    local_memories = []
    optimizer_updates = dict(video_lora=0, action_full=0)
    phase = 'training'
    write_json(out/f'rank_{accelerator.process_index}_status.json', dict(status='running', phase=phase, start_step=start_step))

    def save(step, full):
        write_json(out/f'rank_{accelerator.process_index}_status.json', dict(status='running', step=step, phase='checkpoint', optimizer_updates=dict(optimizer_updates)))
        # All ranks participate only in the small RNG gather; rank 0 writes weights/states.
        states = gathered_objects(rng_state(device), accelerator) if full else None
        if accelerator.is_main_process:
            payload = weights(model, args.variant, step)
            checkpoint = out/f'weights_{step:06d}.pt'
            tmp = checkpoint.with_suffix('.tmp'); torch.save(payload, tmp); tmp.replace(checkpoint)
            if full:
                payload.update(distributed_format='gazewam_accelerate_v1', recipe=recipe,
                               optimizers=[cpu_tree(o.state_dict()) for o in optimizers],
                               schedulers=[s.state_dict() for s in schedulers], rank_rng=states)
                tmp = out/'resume.tmp'; torch.save(payload, tmp)
                current = out/'resume.pt'
                if current.exists(): current.replace(out/'resume_previous.pt')
                tmp.replace(current)
            write_json(out/'latest.json', dict(step=step, weights=str(checkpoint), full_resume_step=step if full else None))
        accelerator.wait_for_everyone()

    for step in range(start_step, args.steps):
        for opt in optimizers: opt.zero_grad(set_to_none=True)
        training_mode(model)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        began = time.monotonic(); video_losses = []; action_losses = []
        write_json(out/f'rank_{accelerator.process_index}_status.json', dict(status='running', step=step, phase='forward_backward', optimizer_updates=dict(optimizer_updates)))
        for k in range(acc):
            ids = local_indices(order, step, k, args.micro, accelerator.num_processes, accelerator.process_index, args.global_batch)
            batch = default_collate([ds[i] for i in ids])
            # Different rank noise streams, deterministic at each global microbatch.
            torch.manual_seed(420000 + step * (args.global_batch // args.micro) + k * accelerator.num_processes + accelerator.process_index)
            before = cache_calls[0]
            with accelerator.accumulate(video_module, action_module):
                lv, la = backward_micro(accelerator, video_module, action_module, batch, vp)
                if cache_calls[0] != before + 1: raise RuntimeError('Expected one Video prefill per action forward')
                video_losses.append(lv); action_losses.append(la)
                if accelerator.sync_gradients:
                    norms = [float(accelerator.clip_grad_norm_(group, 1.)) for group in (vp, ap)]
                    if not all(math.isfinite(n) and n > 0 for n in norms): raise RuntimeError('Nonfinite or zero gradient norm')
                    for name, opt in zip(optimizer_updates, optimizers):
                        write_json(out/f'rank_{accelerator.process_index}_status.json', dict(status='running', step=step, phase='optimizer_'+name, optimizer_updates=dict(optimizer_updates)))
                        opt.step(); optimizer_updates[name] += 1
                    for scheduler in schedulers: scheduler.step()  # Once per global optimizer update, NOT per GPU.
            del batch
        if not accelerator.sync_gradients: raise RuntimeError('Accumulation boundary mismatch')
        optimizer_state_check(optimizers)
        if any(p.grad is not None for p in frozen) or frozen_versions != [p._version for p in frozen]:
            raise RuntimeError('Frozen backbone changed')
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
        free, total = torch.cuda.mem_get_info()
        memory = dict(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                      free_gib_after_step=free/2**30, total_gib=total/2**30)
        local_memories.append(memory)
        metrics = torch.tensor([np.mean(video_losses), np.mean(action_losses)], device=device)
        metrics = accelerator.reduce(metrics, reduction='mean').tolist()
        elapsed_max = max(gathered_objects(elapsed, accelerator))
        memories = gathered_objects(memory, accelerator)
        row = dict(step=step+1, seconds=elapsed_max, video_loss=metrics[0], action_loss=metrics[1], grad_norms=norms,
                   global_batch=args.global_batch, micro=args.micro, accumulation=acc, world_size=accelerator.num_processes,
                   samples_per_second=args.global_batch/elapsed_max, rank_memory=memories,
                   lr=[o.param_groups[0]['lr'] for o in optimizers])
        records.append(row)
        if accelerator.is_main_process:
            with (out/'steps.jsonl').open('a') as handle: handle.write(json.dumps(row)+'\n')
            write_json(out/'status.json', dict(status='running', **row))
            print(json.dumps(row), flush=True)
        if not args.capacity_only and step+1 < args.steps:
            full = (step+1) % args.resume_every == 0
            if full or (step+1) % args.save_every == 0: save(step+1, full)
    if not any(not torch.equal(old, p.detach().flatten()[:64]) for old, p in zip(before_video, vp)):
        raise RuntimeError('Video LoRA did not update')
    if not any(not torch.equal(old, p.detach().flatten()[:64]) for old, p in zip(before_action, ap)):
        raise RuntimeError('Action parameters did not update')
    check_synced(vp + ap, accelerator)
    if optimizer_updates != dict(video_lora=args.steps-start_step, action_full=args.steps-start_step):
        raise RuntimeError('Incomplete joint optimizer updates')
    if not args.capacity_only: save(args.steps, True)
    if args.probe:
        # Every rank checks reload/inference on its own replica, avoiding rank-0-only memory assumptions.
        payload = torch.load(out/f'weights_{args.steps:06d}.pt', map_location='cpu', weights_only=False, mmap=True)
        with torch.no_grad(): vp[0].add_(1)
        restore_weights(model, payload)
        name = next(n for n, p in model.video_expert.named_parameters() if p is vp[0])
        if not torch.equal(vp[0].detach().cpu(), payload['video_lora'][name]): raise RuntimeError('Reload failed')
        del payload
        model.eval()
        sample = ds[order[accelerator.process_index]]; before = cache_calls[0]
        write_json(out/f'rank_{accelerator.process_index}_status.json', dict(status='running', step=args.steps, phase='inference', optimizer_updates=dict(optimizer_updates)))
        with torch.no_grad(), accelerator.autocast():
            prediction = model.infer_action(prompt=None, input_image=sample['video'][:,0].unsqueeze(0).to(device),
                proprio=sample['proprio'], context=sample['context'].unsqueeze(0), context_mask=sample['context_mask'].unsqueeze(0),
                action_horizon=32, num_inference_steps=10, sigma_shift=5., seed=42, video_seed=43, num_video_frames=17)
        if cache_calls[0] != before+1 or not torch.isfinite(prediction['action']).all():
            raise RuntimeError('Action inference check failed')
    rank_summary = dict(rank=accelerator.process_index, optimizer_updates=optimizer_updates,
                        peak_allocated_gib=max(m['peak_allocated_gib'] for m in local_memories),
                        peak_reserved_gib=max(m['peak_reserved_gib'] for m in local_memories),
                        minimum_free_gib=min(m['free_gib_after_step'] for m in local_memories), total_gib=hardware['total_gib'])
    write_json(out/f'rank_{accelerator.process_index}_status.json', dict(status='passed', phase='complete', **rank_summary))
    ranks = gathered_objects(rank_summary, accelerator)
    if accelerator.is_main_process:
        steady = records[1:] or records
        median = statistics.median(r['seconds'] for r in steady)
        summary = dict(status='passed', checks_passed=True, variant=args.variant, completed_steps=args.steps,
                       start_step=start_step, steps_this_run=args.steps-start_step, recipe=recipe,
                       mode='capacity_only' if args.capacity_only else 'probe' if args.probe else 'train',
                       checkpoint_reload_and_inference_checked=args.probe, rank_results=ranks,
                       median_seconds_after_first=median, samples_per_second=args.global_batch/median,
                       load_seconds=load_seconds, weights=None if args.capacity_only else str(out/f'weights_{args.steps:06d}.pt'))
        write_json(out/'summary.json', summary)
        write_json(out/'status.json', dict(status='passed', completed_steps=args.steps))
        print('DISTRIBUTED_TRAINING_PASSED', json.dumps(summary), flush=True)
    accelerator.wait_for_everyone()


def main():
    p = parser(); args = p.parse_args()
    if min(args.steps, args.save_every, args.resume_every, args.expected_world_size) < 1: p.error('Counts must be positive')
    if args.warmup < 0 or args.schedule_steps <= args.warmup or args.steps > args.schedule_steps or args.lr <= 0:
        p.error('Require 0 <= warmup < schedule_steps, steps <= schedule_steps, lr > 0')
    if (args.probe or args.capacity_only) and args.steps < 2: p.error('Probes require at least two optimizer steps')
    if args.capacity_only and args.resume: p.error('Capacity probes must start fresh')
    try: acc = accumulation_steps(args.global_batch, args.micro, args.expected_world_size)
    except ValueError as error: p.error(str(error))
    accelerator = None
    try:
        accelerator = Accelerator(mixed_precision='bf16',
            gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=acc, sync_with_dataloader=False),
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True, broadcast_buffers=False,
                             gradient_as_bucket_view=True), InitProcessGroupKwargs(timeout=timedelta(minutes=15))])
        run(args, accelerator)
    except Exception as error:
        rank = accelerator.process_index if accelerator else int(os.environ.get('RANK', '0'))
        # Preserve failures for the parent batch-search controller, including OOM inside an optimizer step.
        if getattr(args, '_owns_output', False) and args.output.exists():
            status_path = args.output/f'rank_{rank}_status.json'
            previous = json.loads(status_path.read_text()) if status_path.exists() else {}
            failure = dict(previous, status='cuda_oom' if isinstance(error, torch.cuda.OutOfMemoryError) else 'failed',
                           error=repr(error), traceback=traceback.format_exc(), rank=rank)
            write_json(args.output/f'rank_{rank}_failure.json', failure)
            write_json(status_path, failure)
            if rank == 0: write_json(args.output/'status.json', failure)
        raise
    finally:
        if accelerator is not None: accelerator.end_training()


if __name__ == '__main__': main()
