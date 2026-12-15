"""Independent ROI attention residual, with an exactly zero initial contribution."""
import torch
from torch import nn
from torch.nn import functional as F


class ROIAuxiliaryAttention(nn.Module):
    def __init__(self, attention_dim, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.projection = nn.Linear(attention_dim, hidden_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, query, cache, visible):
        # Reuse the layer's normalized/RoPE Action query, but use a separate
        # softmax and output projection. Never concatenate auxiliary K/V into
        # the original mixed video/action attention.
        k, v, roi = cache['roi_k'], cache['roi_v'], cache['roi_mask']
        b, length, width = query.shape
        if k.shape != v.shape or k.shape[:2] != roi.shape or k.shape[0] != b or k.shape[2] != width:
            raise ValueError('Auxiliary ROI cache shape mismatch')
        mask = visible.to(torch.bool) & roi[:, None, :]
        # Also exclude non-ROI values here; cache construction already stores
        # literal zeros. The mask prevents zero keys from taking softmax mass.
        k = k.masked_fill(~roi[..., None], 0)
        v = v.masked_fill(~roi[..., None], 0)
        def heads(x):
            return x.reshape(b, -1, self.num_heads, width // self.num_heads).transpose(1, 2)
        value = F.scaled_dot_product_attention(heads(query), heads(k), heads(v),
                                               attn_mask=mask[:, None])
        value = value.transpose(1, 2).reshape(b, length, width)
        # Explicitly handle empty/masked-out rows, including conditioning dropout.
        value = value.masked_fill(~mask.any(-1, keepdim=True), 0)
        return (self.gate.tanh() * self.projection(value)).to(query.dtype)


def install(action):
    for block in action.blocks:
        if hasattr(block, 'roi_auxiliary'):
            raise ValueError('Auxiliary attention already installed')
        linear = block.self_attn.o
        block.roi_auxiliary = ROIAuxiliaryAttention(
            linear.in_features, linear.out_features, block.num_heads).to(
                device=linear.weight.device, dtype=torch.float32)
