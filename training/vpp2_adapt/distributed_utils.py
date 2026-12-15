"""Shared mechanics for the separate Accelerate trainer; no large model imports."""
import random
import numpy as np
import torch
from torch import nn


def accumulation_steps(global_batch, micro, world_size):
    if min(global_batch, micro, world_size) < 1 or global_batch % (micro * world_size):
        raise ValueError('global_batch must be divisible by micro * world_size, all positive')
    return global_batch // (micro * world_size)


def local_indices(order, step, accumulation_index, micro, world_size, rank, global_batch):
    accumulation_steps(global_batch, micro, world_size)
    if not 0 <= rank < world_size or not 0 <= accumulation_index < global_batch // (micro * world_size):
        raise ValueError('Invalid rank or accumulation index')
    start = step * global_batch + (accumulation_index * world_size + rank) * micro
    result = order[start:start + micro]
    if len(result) != micro:
        raise ValueError('Sample order is too short')
    return result


class LossModule(nn.Module):
    """Register only one optimizer's parameters, while calling the shared backbone.

    Two such DDP modules have disjoint parameter sets. The frozen 14B backbone is
    loaded identically on each rank, never registered/broadcast by either wrapper.
    All differentiable computation is invoked INSIDE DDP.forward, not via .module.
    """
    def __init__(self, parameters, loss_fn):
        super().__init__()
        self.trainable = nn.ParameterList(parameters)
        object.__setattr__(self, '_loss_fn', loss_fn)

    def forward(self, batch):
        return self._loss_fn(batch)


def detached_cache(value):
    if torch.is_tensor(value):
        if value.requires_grad or value.grad_fn is not None:
            raise RuntimeError('Action video KV must remain detached')
    elif isinstance(value, dict):
        for item in value.values(): detached_cache(item)
    elif isinstance(value, (tuple, list)):
        for item in value: detached_cache(item)


def backward_micro(accelerator, video_module, action_module, batch, video_parameters):
    """Both backwards scale exactly once via Accelerator.backward()."""
    with accelerator.autocast():
        video_loss = video_module(batch)
    if not torch.isfinite(video_loss): raise RuntimeError('Nonfinite video loss')
    accelerator.backward(video_loss)
    versions = [None if p.grad is None else p.grad._version for p in video_parameters]
    with accelerator.autocast():
        action_loss = action_module(batch)
    if not torch.isfinite(action_loss): raise RuntimeError('Nonfinite action loss')
    accelerator.backward(action_loss)
    if versions != [None if p.grad is None else p.grad._version for p in video_parameters]:
        raise RuntimeError('Action backward changed Video LoRA gradients')
    return float(video_loss.detach()), float(action_loss.detach())


def cpu_tree(value):
    if torch.is_tensor(value): return value.detach().cpu()
    if isinstance(value, dict): return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_tree(v) for v in value)
    return value


def rng_state(device):
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy']); random.setstate(state['python'])
    if state['cuda'] is not None: torch.cuda.set_rng_state(state['cuda'], device)


def validate_resume(payload, recipe):
    if payload.get('distributed_format') != 'gazewam_accelerate_v1':
        raise ValueError('Use a resume.pt written by the new Accelerate trainer')
    if payload.get('recipe') != recipe:
        differing = sorted(k for k in set(recipe) | set(payload.get('recipe', {}))
                           if recipe.get(k) != payload.get('recipe', {}).get(k))
        raise ValueError('Resume recipe mismatch: ' + ', '.join(differing))
    if len(payload['rank_rng']) != recipe['world_size']:
        raise ValueError('Missing rank RNG states')
