"""Accelerate trainer: stage video (LoRA + detached Query Head), then action.

Video/ROI and Action training support real microbatches. B's frozen sparse video
caches are constructed per sample before the batched Action forward/backward.
Use accumulation and/or DDP to reach --global-batch. --steps counts optimizer
updates within this stage; --schedule-steps fixes the LR horizon across resumes.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin, InitProcessGroupKwargs

from gazewam import paths as P
from training.vpp2_adapt.distributed_utils import LossModule, accumulation_steps, local_indices, cpu_tree, rng_state, restore_rng
from training.vpp2_adapt.run_distributed import gathered_objects, check_synced, optimizer_state_check
from training.vpp2_focus.run import write_json, lr_factor
from training.vpp2_focus.roi_heads import overlap
from .cache import first_frame_cache, predict_box, video_cache
from .data import Dataset
from .models import (build_video, build_action, snapshot, restore,
                     check_payload, training_mode, cache_recipe, payload_conditioning)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('video', 'action'), required=True)
    p.add_argument('--variant', choices=('A', 'B'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--video-checkpoint', type=Path, help='Stage-video weights; required for a NEW action run')
    p.add_argument('--resume', type=Path, help='Full resume.pt from this stage/output')
    p.add_argument('--action-conditioning', choices=('replace', 'first-plus-roi'), default=None,
                   help='B/action: preserve full first KV and add gated ROI refinement; default keeps legacy mode or resumed recipe')
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--schedule-steps', type=int, default=2000)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--micro', type=int, default=1)
    p.add_argument('--global-batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4, help='Video LoRA or full Action learning rate')
    p.add_argument('--roi-lr', type=float, default=1e-4)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--expected-world-size', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--probe', action='store_true', help='Also reload saved weights and check the inference cache/action')
    modes.add_argument('--capacity-only', action='store_true', help='Real optimizer updates; skip checkpoint writes and inference')
    p.add_argument('--capacity-roi', choices=('predicted', 'full-focus'), default='predicted',
                   help='B/action capacity-only: full-focus stresses the largest possible refined region')
    return p


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def validate_resume(saved, recipe):
    if saved.get('resume_format') != 'gazewam_staged_resume_v1':
        raise ValueError('Use a full staged resume.pt, not weights or joint-training checkpoints')
    if saved.get('recipe') != recipe:
        keys = sorted(k for k in set(recipe) | set(saved.get('recipe', {}))
                      if recipe.get(k) != saved.get('recipe', {}).get(k))
        raise ValueError('Resume recipe mismatch: ' + ', '.join(keys))
    if len(saved['rank_rng']) != recipe['world_size']:
        raise ValueError('Missing rank RNG states')


def run(args, acc):
    from training.vpp2_adapt.core import sample_order
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for full VPP2 training')
    if acc.num_processes != args.expected_world_size:
        raise ValueError('Unexpected world size; use scripts/train_staged.sh')
    if str(acc.distributed_type).split('.')[-1] not in ('NO', 'MULTI_GPU'):
        raise ValueError('Only single GPU / DDP are supported')
    device = torch.device('cuda', acc.local_process_index)
    torch.cuda.set_device(device); torch.set_num_threads(8)
    out = args.output.resolve()
    if acc.is_main_process:
        if args.resume:
            if args.resume.resolve().parent != out:
                raise ValueError('Resume must belong to the same output directory')
        elif out.exists() and any(out.iterdir()):
            raise ValueError('Use an empty output directory or --resume')
        out.mkdir(parents=True, exist_ok=True)
    acc.wait_for_everyone(); args._owns_output = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    saved = load(args.resume) if args.resume else None
    if saved is not None:
        check_payload(saved, args.variant, args.stage)
    video_payload = load(args.video_checkpoint) if args.video_checkpoint else None
    if video_payload is not None:
        check_payload(video_payload, args.variant, 'video')
    conditioning = args.action_conditioning or (payload_conditioning(saved) if saved else 'replace')
    if conditioning == 'first-plus-roi' and (args.stage != 'action' or args.variant != 'B'):
        raise ValueError('--action-conditioning first-plus-roi requires --stage action --variant B')
    if saved and payload_conditioning(saved) != conditioning:
        raise ValueError('Cannot change action conditioning on resume')
    source_hash = (digest(args.video_checkpoint) if args.video_checkpoint else
                   saved['recipe']['video_checkpoint_sha256'] if saved else None)
    code_paths = list(Path(__file__).parent.glob('*.py')) + [
        P.ROOT / 'training/vpp2_focus/ras.py', P.ROOT / 'training/vpp2_focus/roi_heads.py',
        P.ROOT / 'training/vpp2_focus/lora.py', P.ROOT / 'training/vpp2_adapt/core.py',
        P.ROOT / 'training/vpp2_adapt/distributed_utils.py']
    recipe = dict(stage=args.stage, variant=args.variant, micro=args.micro,
                  global_batch=args.global_batch, world_size=acc.num_processes,
                  lr=args.lr, roi_lr=args.roi_lr, warmup=args.warmup,
                  schedule_steps=args.schedule_steps, seed=args.seed, capacity_roi=args.capacity_roi,
                  video_checkpoint_sha256=source_hash, cache_recipe=cache_recipe(conditioning),
                  video_initialization='libero/video_step010000.pt',
                  action_initialization='libero/action_step030000.pt',
                  dataset_sha256=digest(P.FOCUS_DATASET / 'episodes.jsonl'),
                  weights_manifest_sha256=digest(P.ROOT / 'manifests/vpp2_weights.json'),
                  vpp2_revision=P.source_revision(P.VPP2_REPO), torch=torch.__version__,
                  vpp2_mot_sha256=digest(P.VPP2_REPO / 'src/vpp2/models/wan21_14b/mot.py'),
                  implementation_sha256={str(p.relative_to(P.ROOT)): digest(p) for p in sorted(code_paths)})
    if saved:
        validate_resume(saved, recipe)
    start = saved['step'] if saved else 0
    if start >= args.steps:
        raise ValueError('--steps must exceed saved optimizer step')
    ds = Dataset(args.variant, args.stage)
    # Retain the episode-balanced sample order used in the joint experiments.
    order = sample_order(ds, args.steps * args.global_batch)
    if acc.is_main_process:
        write_json(out / 'run.json', dict(recipe=recipe, target_steps=args.steps,
                   episodes=len(ds.episodes), split='all', old_val_in_training=True,
                   roi_gradient_to_video=False, probe=args.probe, capacity_only=args.capacity_only))
        write_json(out / 'status.json', dict(status='loading', stage=args.stage, start_step=start))
    print(f'Loading stage={args.stage} variant={args.variant} rank={acc.process_index}', flush=True)
    cache = None
    if args.stage == 'video':
        model, head = build_video(args.variant)
        groups = [[p for p in model.parameters() if p.requires_grad]]
        names = ['video_lora']
        funcs = [lambda batch: model.training_loss(batch)[0]]
        if head is not None:
            def roi_loss(batch):
                entries, _ = first_frame_cache(model, batch)
                last = entries[-1]
                k, v = last['k'], last['v']
                del entries, last  # retain only the deep K/V for head backward
                box = predict_box(head, k, v)
                target = batch['roi_target'].to(device)
                iou, giou, coverage, area = overlap(box, target)
                roi_metrics[:] = [float(x.detach().mean()) for x in (iou, coverage, area)]
                return 5 * F.l1_loss(box, target) + 2 * (1 - giou).mean()
            groups.append(list(head.parameters())); names.append('roi_head'); funcs.append(roi_loss)
    else:
        model, head, cache, _ = build_action(args.variant, saved or video_payload, conditioning)
        cache.full_focus_stress = args.capacity_roi == 'full-focus'
        groups = [list(model.action_expert.parameters()) + list(model.proprio_encoder.parameters())]
        names = ['action_full']; funcs = [lambda batch: model.training_loss(batch)[0]]
    if saved:
        restore(model, head, saved, args.variant, args.stage)
    del video_payload
    trainable = [p for group in groups for p in group]
    actual = [p for p in model.parameters() if p.requires_grad]
    if head is not None:
        actual += [p for p in head.parameters() if p.requires_grad]
    if {id(p) for p in actual} != {id(p) for p in trainable} or len({id(p) for p in trainable}) != len(trainable):
        raise RuntimeError('Optimizer coverage mismatch')
    if any(p.dtype != torch.float32 or p.device != device for p in trainable):
        raise RuntimeError('Trainable parameters must be FP32 on the rank device')
    optimizers = [torch.optim.AdamW(group, lr=args.roi_lr if name == 'roi_head' else args.lr,
                  betas=(.9, .95) if args.stage == 'action' else (.9, .999), weight_decay=.01,
                  foreach=False) for name, group in zip(names, groups)]
    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, dict(
                  warmup_steps=args.warmup, schedule_steps=args.schedule_steps))) for opt in optimizers]
    if saved:
        for opt, state in zip(optimizers, saved['optimizers']): opt.load_state_dict(state)
        for scheduler, state in zip(schedulers, saved['schedulers']): scheduler.load_state_dict(state)
    modules = [LossModule(group, func) for group, func in zip(groups, funcs)]
    prepared = acc.prepare(*modules, *optimizers)
    modules, optimizers = list(prepared[:len(groups)]), list(prepared[len(groups):])
    if saved:
        restore_rng(saved['rank_rng'][acc.process_index], device)
    del saved
    check_synced(trainable, acc)
    frozen = [p for p in model.parameters() if not p.requires_grad]
    if head is not None: frozen += [p for p in head.parameters() if not p.requires_grad]
    versions = [p._version for p in frozen]
    before = [[p.detach().flatten()[:64].clone() for p in group] for group in groups]
    roi_metrics = []
    if acc.is_main_process:
        write_json(out / 'trainability.json', dict(stage=args.stage,
                   groups={name: sum(p.numel() for p in group) for name, group in zip(names, groups)},
                   frozen_parameters=sum(p.numel() for p in frozen), optimizer_coverage='100%',
                   trainable_dtype='float32', gpu=torch.cuda.get_device_name()))

    def save(step):
        states = gathered_objects(rng_state(device), acc)
        if acc.is_main_process:
            payload = snapshot(model, head, args.variant, args.stage, step)
            payload['provenance'] = recipe
            checkpoint = out / f'weights_{step:06d}.pt'
            tmp = checkpoint.with_suffix('.tmp'); torch.save(payload, tmp); tmp.replace(checkpoint)
            payload.update(resume_format='gazewam_staged_resume_v1', recipe=recipe,
                           optimizers=[cpu_tree(o.state_dict()) for o in optimizers],
                           schedulers=[s.state_dict() for s in schedulers], rank_rng=states)
            tmp = out / 'resume.tmp'; torch.save(payload, tmp)
            if (out / 'resume.pt').exists(): (out / 'resume.pt').replace(out / 'resume_previous.pt')
            tmp.replace(out / 'resume.pt')
            write_json(out / 'latest.json', dict(step=step, weights=str(checkpoint)))
        acc.wait_for_everyone()

    accumulation = accumulation_steps(args.global_batch, args.micro, acc.num_processes)
    records = []
    memory_records = []
    optimizer_updates = dict.fromkeys(names, 0)
    for step in range(start, args.steps):
        training_mode(model, head, args.stage)
        for opt in optimizers: opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        began = time.monotonic(); losses = np.zeros(len(groups)); roi_rows = []
        for micro in range(accumulation):
            ids = local_indices(order, step, micro, args.micro, acc.num_processes, acc.process_index, args.global_batch)
            batch = default_collate([ds[i] for i in ids])
            torch.manual_seed(args.seed * 10000 + step * (args.global_batch // args.micro) + micro * acc.num_processes + acc.process_index)
            calls = cache.calls if cache else 0
            with acc.accumulate(*modules):
                # Separate backwards free Video activations before the ROI-only graph.
                for index, module in enumerate(modules):
                    with acc.autocast(): loss = module(batch)
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                    acc.backward(loss); losses[index] += float(loss.detach()) / accumulation
                    del loss
                if head is not None and args.stage == 'video': roi_rows.append(list(roi_metrics))
                if cache and cache.calls != calls + 1: raise RuntimeError('Expected exactly one cache construction')
                if acc.sync_gradients:
                    norms = [float(acc.clip_grad_norm_(group, 1.)) for group in groups]
                    if not all(math.isfinite(n) and n > 0 for n in norms):
                        raise RuntimeError('Nonfinite or zero gradient norm')
                    for name, opt in zip(names, optimizers):
                        opt.step(); optimizer_updates[name] += 1
                    for scheduler in schedulers: scheduler.step()
            del batch
        if not acc.sync_gradients: raise RuntimeError('Accumulation boundary mismatch')
        if versions != [p._version for p in frozen] or any(p.grad is not None for p in frozen):
            raise RuntimeError('Frozen Video/ROI/auxiliary weights changed')
        optimizer_state_check(optimizers)
        torch.cuda.synchronize()
        elapsed = max(gathered_objects(time.monotonic() - began, acc))
        metrics = acc.reduce(torch.tensor(losses, device=device), reduction='mean').tolist()
        free, total = torch.cuda.mem_get_info()
        local_memory = dict(rank=acc.process_index,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            free_gib_after_step=free / 2**30, total_gib=total / 2**30)
        memory_records.append(local_memory)
        memory = gathered_objects(local_memory, acc)
        record = dict(step=step + 1, seconds=elapsed, losses=dict(zip(names, metrics)),
                      grad_norms=dict(zip(names, norms)), rank_memory=memory,
                      global_batch=args.global_batch, world_size=acc.num_processes,
                      micro=args.micro, accumulation=accumulation,
                      lr=[opt.param_groups[0]['lr'] for opt in optimizers], cache=cache.last if cache else None)
        if conditioning == 'first-plus-roi':
            record['auxiliary_gates'] = [float(b.roi_auxiliary.gate.detach().tanh())
                                         for b in model.action_expert.blocks]
        if roi_rows:
            means = acc.reduce(torch.tensor(np.mean(roi_rows, axis=0), device=device), reduction='mean').tolist()
            record['roi_training_metrics'] = dict(zip(('iou', 'coverage', 'area'), means))
        records.append(record)
        if acc.is_main_process:
            with (out / 'steps.jsonl').open('a') as f: f.write(json.dumps(record) + '\n')
            write_json(out / 'status.json', dict(status='running', stage=args.stage, **record))
            print(json.dumps(record), flush=True)
        if not args.capacity_only and (step + 1) % args.save_every == 0 and step + 1 < args.steps: save(step + 1)
    for name, old, group in zip(names, before, groups):
        if not any(not torch.equal(a, p.detach().flatten()[:64]) for a, p in zip(old, group)):
            raise RuntimeError(f'{name} did not update')
    check_synced(trainable, acc)
    if not args.capacity_only: save(args.steps)
    probe = None
    if args.probe:
        payload = load(out / f'weights_{args.steps:06d}.pt')
        reference = trainable[0].detach().clone()
        with torch.no_grad(): trainable[0].add_(1)
        restore(model, head, payload, args.variant, args.stage)
        if not torch.equal(reference, trainable[0]): raise RuntimeError('Checkpoint reload failed')
        del payload, reference
        model.eval()
        if head is not None: head.eval()
        batch = default_collate([ds[order[acc.process_index]]])
        with torch.no_grad(), acc.autocast():
            if args.stage == 'action':
                timings = []
                for _ in range(3):
                    torch.cuda.synchronize(); inference_start = time.monotonic()
                    result = model.infer_action(prompt=None, input_image=batch['video'][:, :, 0].to(device),
                        proprio=batch['proprio'][:, 0], context=batch['context'], context_mask=batch['context_mask'],
                        action_horizon=32, num_inference_steps=10, sigma_shift=5., seed=42, video_seed=43,
                        rand_device='cpu', num_video_frames=17)
                    torch.cuda.synchronize(); timings.append(time.monotonic() - inference_start)
                if result['action'].shape != (32, 7) and result['action'].shape != (1, 32, 7):
                    raise RuntimeError('Unexpected action shape')
                if not torch.isfinite(result['action']).all(): raise RuntimeError('Nonfinite inference action')
                probe = dict(reload_exact=True, action_finite=True, cache=cache.last,
                             inference_seconds=timings, warm_inference_median_seconds=statistics.median(timings[1:]))
            elif head is not None:
                entries, info = first_frame_cache(model, batch)
                box = predict_box(head, entries[-1]['k'], entries[-1]['v'])
                if not torch.isfinite(box).all(): raise RuntimeError('Nonfinite ROI')
                probe = dict(reload_exact=True, roi_box=box.cpu().tolist(), cache=info)
            else:
                loss, _ = model.training_loss(batch)
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite reloaded video loss')
                probe = dict(reload_exact=True, video_loss_finite=True)
    rank_summary = dict(rank=acc.process_index, optimizer_updates=optimizer_updates,
                        peak_allocated_gib=max(m['peak_allocated_gib'] for m in memory_records),
                        peak_reserved_gib=max(m['peak_reserved_gib'] for m in memory_records),
                        minimum_free_gib_after_step=min(m['free_gib_after_step'] for m in memory_records),
                        total_gib=memory_records[0]['total_gib'], gpu=torch.cuda.get_device_name())
    rank_results = gathered_objects(rank_summary, acc)
    if acc.is_main_process:
        seconds = statistics.median(r['seconds'] for r in (records[1:] or records))
        summary = dict(status='passed', stage=args.stage, variant=args.variant, completed_steps=args.steps,
                       start_step=start, probe=probe, steps_this_run=args.steps - start,
                       mode='capacity_only' if args.capacity_only else 'probe' if args.probe else 'train',
                       recipe=recipe, rank_results=rank_results, median_seconds_after_first=seconds,
                       samples_per_second=args.global_batch / seconds,
                       weights=None if args.capacity_only else str(out / f'weights_{args.steps:06d}.pt'))
        write_json(out / 'summary.json', summary); write_json(out / 'status.json', summary)
        print('STAGED_TRAINING_PASSED', json.dumps(summary), flush=True)
    acc.wait_for_everyone()


def main():
    p = parser(); args = p.parse_args()
    if min(args.steps, args.save_every, args.expected_world_size, args.global_batch, args.micro) < 1:
        p.error('Counts must be positive')
    if not 0 <= args.warmup < args.schedule_steps or args.steps > args.schedule_steps or min(args.lr, args.roi_lr) <= 0:
        p.error('Require 0 <= warmup < schedule_steps; steps <= schedule_steps; positive LR')
    if args.probe and args.steps < 2: p.error('Use at least 2 optimizer steps for a probe')
    if args.capacity_only and (args.steps < 3 or args.resume):
        p.error('Capacity tests require at least 3 steps and a fresh run')
    if args.capacity_roi != 'predicted' and not (args.capacity_only and args.stage == 'action' and args.variant == 'B'):
        p.error('--capacity-roi full-focus is restricted to B action --capacity-only')
    if args.stage == 'action' and not args.resume and not args.video_checkpoint:
        p.error('A new action run requires --video-checkpoint from stage video')
    if args.stage == 'video' and args.video_checkpoint:
        p.error('Use --resume to continue stage video')
    if args.action_conditioning == 'first-plus-roi' and (args.stage != 'action' or args.variant != 'B'):
        p.error('--action-conditioning first-plus-roi requires --stage action --variant B')
    try: n = accumulation_steps(args.global_batch, args.micro, args.expected_world_size)
    except ValueError as error: p.error(str(error))
    accelerator = Accelerator(mixed_precision='bf16',
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=n, sync_with_dataloader=False),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False, broadcast_buffers=False,
                         gradient_as_bucket_view=True), InitProcessGroupKwargs(timeout=timedelta(minutes=30))])
    try:
        run(args, accelerator)
    except Exception as error:
        if getattr(args, '_owns_output', False):
            failure = dict(status='cuda_oom' if isinstance(error, torch.cuda.OutOfMemoryError) else 'failed',
                           error=repr(error), traceback=traceback.format_exc(), stage=args.stage,
                           rank=accelerator.process_index)
            write_json(args.output / f'rank_{accelerator.process_index}_failure.json', failure)
            if accelerator.is_main_process: write_json(args.output / 'status.json', failure)
        raise
    finally:
        accelerator.end_training()


if __name__ == '__main__':
    main()
