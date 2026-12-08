"""Small numerical tests independent of VPP2 weights/GPU."""
import unittest
import torch
from torch import nn
from .lora import LoRALinear, adapter_state, load_adapter


class LoRATest(unittest.TestCase):
    def test_identity_gradient_and_reload(self):
        torch.manual_seed(3)
        base = nn.Linear(7, 5)
        layer = LoRALinear(base, rank=2, alpha=4)
        x = torch.randn(4,7)
        self.assertTrue(torch.equal(base(x),layer(x)))
        old=base.weight.detach().clone()
        optim=torch.optim.AdamW([layer.lora_A,layer.lora_B],lr=.01)
        layer(x).square().mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(layer.lora_B.grad.abs().sum().item(),0)
        optim.step()
        self.assertTrue(torch.equal(old,base.weight))
        expected=layer(x).detach()
        state=adapter_state(layer)
        with torch.no_grad():layer.lora_B.zero_()
        load_adapter(layer,state)
        self.assertTrue(torch.equal(expected,layer(x)))
        with self.assertRaises(ValueError):load_adapter(layer,{})

    def test_matches_merged_linear(self):
        layer=LoRALinear(nn.Linear(7,5),rank=2,alpha=3)
        with torch.no_grad():layer.lora_B.normal_()
        x=torch.randn(4,7)
        merged=layer.base.weight+layer.scale*(layer.lora_B@layer.lora_A)
        torch.testing.assert_close(layer(x),torch.nn.functional.linear(x,merged,layer.base.bias))


if __name__=='__main__':unittest.main()
