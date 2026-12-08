"""Explicit, dependency-free linear LoRA; base tensors never enter the optimizer."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank=16, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base = self.base(x)
        # FP32 master parameters; matmuls follow the model's activation dtype.
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return base + delta.to(base.dtype) * self.scale


def inject(dit, rank=16, alpha=16, image_projections=True):
    dit.requires_grad_(False)
    suffixes = ['self_attn.' + s for s in ('q','k','v','o')]
    suffixes += ['cross_attn.' + s for s in ('q','k','v','o')]
    suffixes += ['ffn.0', 'ffn.2']
    if image_projections:
        suffixes += ['cross_attn.k_img', 'cross_attn.v_img']
    names = [n for n,m in dit.named_modules() if n.startswith('blocks.')
             and isinstance(m, nn.Linear) and any(n.endswith('.'+s) for s in suffixes)]
    expected = len(dit.blocks) * len(suffixes)
    if len(names) != expected:
        raise RuntimeError(f'Unexpected DiT structure: matched {len(names)}, expected {expected}')
    for name in names:
        parent, leaf = name.rsplit('.', 1)
        owner = dit.get_submodule(parent)
        setattr(owner, leaf, LoRALinear(getattr(owner, leaf), rank, alpha))
    return names


def adapter_state(dit):
    return {n:p.detach().cpu().clone() for n,p in dit.named_parameters() if 'lora_' in n}


def load_adapter(dit, state):
    params = dict(dit.named_parameters())
    expected = {n for n in params if 'lora_' in n}
    if set(state) != expected:
        raise ValueError('Adapter keys do not match the injected model')
    with torch.no_grad():
        for name, value in state.items():
            if params[name].shape != value.shape:
                raise ValueError(f'Adapter shape mismatch: {name}')
            params[name].copy_(value)
