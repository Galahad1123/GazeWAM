"""Shared training/inference cache: full first pass, focus-only sparse refresh.

The cache from forward 5 is returned (there is no hidden sixth forward).
Unselected K/V remain from forward 1 at every layer. Latents follow the Euler
schedule using cached velocity outside the ROI, as in the existing RAS experiment.
"""
import torch
from torch.nn import functional as F

from training.vpp2_focus.ras import RegionRefresh
from training.vpp2_focus.roi_heads import box_mask


def predict_box(head, k, v):
    # Identical FP32 head arithmetic in stage 1, stage 2 and inference.
    with torch.autocast(device_type=k.device.type, enabled=False):
        return head(k.detach(), v.detach())


def focus_indices(box, halo=1):
    if box.shape != (1, 4) or not torch.isfinite(box).all():
        raise ValueError('ROI must be one finite normalized xyxy box')
    if halo < 0 or halo > 13:
        raise ValueError('halo must be between 0 and 13 tokens')
    spatial = box_mask(box)
    if halo:
        spatial = F.max_pool2d(spatial[:, None].float(), 2 * halo + 1,
                              stride=1, padding=halo)[:, 0].bool()
    mask = torch.zeros((5, 14, 28), dtype=torch.bool, device=box.device)
    # All five temporal slices, including frame zero; ONLY the focus half.
    mask[:, :, 14:] = spatial[0]
    ids = mask.flatten().nonzero(as_tuple=False).flatten()
    if not ids.numel():
        raise ValueError('Predicted ROI selected no tokens')
    return ids


@torch.no_grad()
def video_cache(dit, scheduler, latents, context, context_mask, condition_latents,
                clip_fea, *, head=None, steps=1, halo=1, active_override=None,
                full_focus=False, conditioning='replace'):
    """Full passes support batching; sparse caches retain independent sample ROIs.

Five-pass caches are built sample by sample, then used by a genuinely batched
Action forward/backward. This avoids padding/union masks changing ROI semantics.
active_override is for equivalence tests. full_focus is a capacity stress mode.
"""
    batch_size = latents.shape[0]
    if conditioning not in ('replace', 'first-plus-roi'):
        raise ValueError('Unknown action conditioning mode')
    if conditioning == 'first-plus-roi' and steps != 5:
        raise ValueError('Auxiliary ROI conditioning requires five passes')
    if batch_size < 1 or steps not in (1, 5):
        raise ValueError('Cache requires a positive batch and 1 or 5 video forwards')
    if full_focus and steps != 5:
        raise ValueError('Full focus stress applies only to the five-pass B cache')
    if dit.video_attention_mask_mode != 'bidirectional':
        raise ValueError('Sparse cache currently supports bidirectional Video attention only')
    if steps == 5 and head is None and active_override is None:
        raise ValueError('Five-step focus cache requires a trained Query Head')
    if steps == 5 and batch_size > 1:
        # Preallocate destinations instead of retaining every single-sample cache
        # plus a second equally large torch.cat allocation.
        merged = None
        reports = []
        def sample(value, index):
            return None if value is None else value[index:index + 1]
        for index in range(batch_size):
            override = active_override[index] if isinstance(active_override, (list, tuple)) else active_override
            entries, report = video_cache(
                dit, scheduler, latents[index:index + 1], sample(context, index),
                sample(context_mask, index), sample(condition_latents, index), sample(clip_fea, index),
                head=head, steps=steps, halo=halo, active_override=override, full_focus=full_focus,
                conditioning=conditioning)
            if merged is None:
                merged = [{key: value.new_empty((batch_size, *value.shape[1:]))
                           for key, value in entry.items()} for entry in entries]
            for destination, entry in zip(merged, entries):
                for key in entry:
                    destination[key][index:index + 1].copy_(entry[key])
            reports.append(report)
            del entries, entry
        return merged, dict(forwards=steps * batch_size, forwards_per_sample=steps,
                            batch_size=batch_size, execution='independent_video_caches_batched_action',
                            per_sample=reports, full_focus_stress=full_focus, conditioning=conditioning)
    box_result = []

    def select(k, v):
        if active_override is not None:
            return active_override.to(k.device)
        box = predict_box(head, k, v)
        box_result.append(box.detach().cpu().tolist()[0])
        if full_focus:
            return focus_indices(torch.tensor([[0., 0., 1., 1.]], device=k.device), halo=0)
        return focus_indices(box, halo)

    # RegionRefresh calls a callable after forward 1. No selector is needed for A.
    selector = select if steps == 5 else torch.empty(0, dtype=torch.long)
    was_training = dit.training
    checkpointing = dit.use_gradient_checkpointing
    dit.eval(); dit.use_gradient_checkpointing = False
    try:
        ts, deltas = scheduler.build_inference_schedule(
            num_inference_steps=steps, device=latents.device,
            dtype=latents.dtype, shift_override=3.)
        with RegionRefresh(dit, selector) as refresh:
            first = None
            for index, (t, delta) in enumerate(zip(ts, deltas)):
                prediction = dit(x=latents, timestep=t.reshape(1), context=context,
                                 context_mask=context_mask, condition_latents=condition_latents,
                                 clip_fea=clip_fea)
                if index == 0 and conditioning == 'first-plus-roi':
                    # RAS mutates its cache in-place on later steps. Own a full,
                    # independent first-pass copy before any sparse refresh.
                    first = [dict(k=refresh.cache[i][0].clone(), v=refresh.cache[i][1].clone())
                             for i in range(len(dit.blocks))]
                # We need the last forward's K/V, not an unused final latent update.
                if index + 1 < steps:
                    latents = scheduler.step(prediction, delta, latents)
            cache = [dict(k=refresh.cache[i][0], v=refresh.cache[i][1])
                     for i in range(len(dit.blocks))]
            if first is not None:
                roi = torch.zeros(cache[0]['k'].shape[:2], device=latents.device, dtype=torch.bool)
                roi[:, refresh.active] = True
                for original, refined in zip(first, cache):
                    original.update(roi_k=refined['k'].masked_fill_(~roi[..., None], 0),
                                    roi_v=refined['v'].masked_fill_(~roi[..., None], 0),
                                    roi_mask=roi)
                cache = first
            trace = [dict(row) for row in refresh.trace]
        return cache, dict(forwards=steps, trace=trace, batch_size=batch_size,
                           full_focus_stress=full_focus, conditioning=conditioning,
                           roi_box=box_result[0] if box_result else None)
    finally:
        dit.train(was_training); dit.use_gradient_checkpointing = checkpointing


@torch.no_grad()
def first_frame_cache(video, batch):
    """ROI training features: current RGB + text + independent pure noise only."""
    image = batch['video'][:, :, 0].to(video.device, video.torch_dtype)
    if image.ndim != 4 or tuple(image.shape[1:]) != (3, 224, 448):
        raise ValueError('Query Head expects primary|focus at 224x448')
    # The upstream image VAE helper accepts only one image. The DiT and Query
    # Head below still process the complete microbatch in one forward each.
    condition = torch.cat([video._encode_input_image_latents_tensor(frame[None], tiled=False)
                           for frame in image], dim=0)
    clip = video._encode_clip_fea_from_image(image)
    latents = torch.randn((len(image), 16, 5, 28, 56), device=image.device, dtype=image.dtype)
    return video_cache(video.dit, video.infer_video_scheduler, latents,
                       batch['context'].to(image.device, image.dtype),
                       batch['context_mask'].to(image.device), condition, clip)


class ActionCache:
    """Install on the action model so training and infer_action share this route."""
    def __init__(self, model, variant, head=None, halo=1, conditioning='replace'):
        if variant not in ('A', 'B') or (variant == 'B' and head is None):
            raise ValueError('B requires a Query Head')
        if model.mot.use_video_tokens or model.mot.use_fixed_video_layers is not None:
            raise ValueError('Staged training needs direct K/V at every layer')
        self.model = model
        self.variant = variant
        self.head = head
        self.halo = halo
        if conditioning == 'first-plus-roi' and variant != 'B':
            raise ValueError('Auxiliary ROI conditioning is only supported for B')
        self.conditioning = conditioning
        self.full_focus_stress = False
        self.calls = 0
        self.last = None
        self.original = model._build_frozen_video_cache
        model._build_frozen_video_cache = self

    @torch.no_grad()
    def __call__(self, latents, timestep_video, context, context_mask,
                 condition_latents, clip_fea, action_seq_len,
                 fuse_vae_embedding_in_latents=False, return_video_prediction=False,
                 allow_trainable_video=False, action_visible_video_frames=None,
                 max_video_layers=None):
        if return_video_prediction or allow_trainable_video or max_video_layers is not None:
            raise ValueError('Staged cache supports frozen action conditioning, not auxiliary video rendering')
        if fuse_vae_embedding_in_latents:
            raise ValueError('Expected separate I2V conditioning')
        if not torch.all(timestep_video == self.model.train_video_scheduler.num_train_timesteps):
            raise ValueError('First video pass must start at pure noise')
        expected_shape = (latents.shape[0], 16, 5, 28, 28 if self.variant == 'A' else 56)
        if tuple(latents.shape) != expected_shape:
            raise ValueError(f'Expected latent shape {expected_shape}, got {tuple(latents.shape)}')
        # Video was trained on text only. Proprio is appended as the last context
        # token by VPP2, and remains available to the Action expert, not the Video.
        if context.shape[1] not in (128, 129):
            raise ValueError('Expected 128 text tokens and optional trailing proprio token')
        cache, self.last = video_cache(
            self.model.video_expert, self.model.infer_video_scheduler, latents,
            context[:, :128], context_mask[:, :128], condition_latents, clip_fea,
            head=self.head, steps=1 if self.variant == 'A' else 5, halo=self.halo,
            full_focus=self.full_focus_stress, conditioning=self.conditioning)
        self.calls += 1
        seq = cache[0]['k'].shape[1]
        visible = self.model.action_visible_video_frames if action_visible_video_frames is None else action_visible_video_frames
        mask = self.model._build_mot_attention_mask(
            video_seq_len=seq, action_seq_len=action_seq_len, video_tokens_per_frame=seq // 5,
            device=latents.device, action_visible_video_frames=visible)
        return cache, mask, seq

    def close(self):
        self.model._build_frozen_video_cache = self.original
