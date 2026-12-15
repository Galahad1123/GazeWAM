"""Model construction and versioned, self-contained staged checkpoints."""
import sys
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from gazewam import paths as P
from training.vpp2_focus.lora import inject, adapter_state, load_adapter
from training.vpp2_focus.roi_heads import QueryHead

sys.path.insert(0, str(P.VPP2_REPO / 'src'))
FORMAT = 'gazewam_staged_v1'
AUX_FORMAT = 'gazewam_staged_aux_v1'
CACHE_RECIPE = dict(video_steps_A=1, video_steps_B=5, roi_source='query_first_pass',
                    refined_region='focus_only_all_5_latent_frames', halo=1,
                    video_sigma_shift=3., action_steps=10, action_sigma_shift=5.,
                    text_tokens=128, video_proprio=False, action_visible_video_frames=3,
                    video_lora_rank=16, video_lora_alpha=16)


def cache_recipe(conditioning='replace'):
    if conditioning == 'replace':
        return dict(CACHE_RECIPE)
    if conditioning != 'first-plus-roi':
        raise ValueError('Unknown action conditioning mode')
    return dict(CACHE_RECIPE, action_conditioning='first-plus-roi',
                main_cache='full_first_pass', auxiliary_cache='fifth_pass_roi_zero_elsewhere',
                auxiliary_attention='separate_softmax_post_block_residual',
                auxiliary_gate='per_layer_tanh_zero_init', auxiliary_visibility='roi_and_action_mask')


def payload_conditioning(payload):
    return payload.get('cache_recipe', {}).get('action_conditioning', 'replace')


def build_video(variant):
    cfg = OmegaConf.load(P.VPP2_REPO / 'configs/libero/train_video.yaml').model
    cfg.model_id = str(P.VPP2_WEIGHTS / 'Wan2.1-I2V-14B-480P')
    cfg.tokenizer_model_id = str(Path(cfg.model_id) / 'google/umt5-xxl')
    cfg.dit_checkpoint_path = str(P.VPP2_WEIGHTS / 'libero/video_step010000.pt')
    cfg.load_text_encoder = False
    cfg.tokenizer_max_len = 128
    model = instantiate(cfg, model_dtype=torch.bfloat16, device='cuda').eval().requires_grad_(False)
    inject(model.dit, 16, 16, True)
    model.dit.use_gradient_checkpointing = True
    head = QueryHead().to('cuda') if variant == 'B' else None
    return model, head


def check_payload(payload, variant, stage=None):
    conditioning = payload_conditioning(payload)
    expected_format = AUX_FORMAT if conditioning == 'first-plus-roi' else FORMAT
    if payload.get('format') != expected_format or payload.get('variant') != variant:
        raise ValueError('Checkpoint format/variant mismatch; use staged checkpoints')
    if stage is not None and payload.get('stage') != stage:
        raise ValueError(f'Expected a {stage} checkpoint')
    if payload.get('cache_recipe') != cache_recipe(conditioning):
        raise ValueError('Checkpoint cache recipe mismatch')
    if conditioning == 'first-plus-roi' and (variant != 'B' or payload.get('stage') != 'action'):
        raise ValueError('Auxiliary checkpoints must be B/action')
    if variant == 'B' and not payload.get('roi_head'):
        raise ValueError('B checkpoint is missing the trained Query Head')


def restore(model, head, payload, variant, stage):
    check_payload(payload, variant, stage)
    dit = model.dit if stage == 'video' else model.video_expert
    load_adapter(dit, payload['video_lora'])
    if head is not None:
        head.load_state_dict(payload['roi_head'])
    if stage == 'action':
        if getattr(model, 'staged_conditioning', 'replace') != payload_conditioning(payload):
            raise ValueError('Cannot restore a checkpoint into a different action architecture')
        model.action_expert.load_state_dict(payload['action'])
        model.proprio_encoder.load_state_dict(payload['proprio'])


def build_action(variant, video_payload, conditioning=None):
    from training.vpp2_adapt.core import build
    from .cache import ActionCache
    check_payload(video_payload, variant)
    recorded = payload_conditioning(video_payload)
    conditioning = recorded if conditioning is None else conditioning
    cache_recipe(conditioning)
    if conditioning == 'first-plus-roi' and variant != 'B':
        raise ValueError('Auxiliary ROI conditioning requires variant B')
    if video_payload['stage'] == 'action' and conditioning != recorded:
        raise ValueError('Action checkpoint architecture cannot be changed on resume/inference')
    if conditioning == 'first-plus-roi':
        from vpp2.models.wan21_14b.mot import MoT
        if not getattr(MoT, 'supports_roi_auxiliary_cache', False):
            raise RuntimeError('ROI auxiliary mode requires the updated GazeWAM vendored MoT; check VPP2_REPO')
    # Reuse exactly the previous experiment's initialization: released LIBERO
    # video 10000 + action 30000. This is staged fine-tuning, not scratch training.
    model, video, _, _, cfg = build()
    model.staged_conditioning = conditioning
    if conditioning == 'first-plus-roi':
        from .roi_auxiliary import install
        install(model.action_expert)
    head = QueryHead().cuda() if variant == 'B' else None
    load_adapter(model.video_expert, video_payload['video_lora'])
    if head is not None:
        head.load_state_dict(video_payload['roi_head'])
        head.eval().requires_grad_(False)
    if video_payload['stage'] == 'action':
        restore(model, head, video_payload, variant, 'action')
    model.eval().requires_grad_(False)
    model.action_expert.float().requires_grad_(True)
    model.proprio_encoder.float().requires_grad_(True)
    model.video_expert.use_gradient_checkpointing = False
    cache = ActionCache(model, variant, head, CACHE_RECIPE['halo'], conditioning)
    return model, head, cache, cfg


def snapshot(model, head, variant, stage, step):
    from training.vpp2_adapt.core import cpu_state
    dit = model.dit if stage == 'video' else model.video_expert
    conditioning = getattr(model, 'staged_conditioning', 'replace') if stage == 'action' else 'replace'
    result = dict(format=AUX_FORMAT if conditioning == 'first-plus-roi' else FORMAT,
                  variant=variant, stage=stage, step=step,
                  cache_recipe=cache_recipe(conditioning), video_lora=adapter_state(dit),
                  roi_head=cpu_state(head) if head is not None else None)
    if stage == 'action':
        result.update(action=cpu_state(model.action_expert), proprio=cpu_state(model.proprio_encoder))
    return result


def training_mode(model, head, stage):
    model.eval()
    if stage == 'video':
        model.dit.train()
        model.dit.use_gradient_checkpointing = True
        if head is not None:
            head.train()
    else:
        model.action_expert.train()
        model.proprio_encoder.train()
        model.mot.training = True
        model.action_expert.use_gradient_checkpointing = True
        model.mot.mot_checkpoint_mixed_attn = True
