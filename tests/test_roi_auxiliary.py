"""Numerical tests of the real Wan/Action/MoT route with tiny CPU models."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party/vpp2/src'))
from vpp2.models.wan21_14b.wan_video_dit import WanVideoDiT
from vpp2.models.wan21_14b.action_dit import ActionDiT
from vpp2.models.wan21_14b.mot import MoT
from vpp2.models.wan21_14b.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from training.vpp2_staged.cache import video_cache
from training.vpp2_staged.roi_auxiliary import install, ROIAuxiliaryAttention
from training.vpp2_staged.models import snapshot, restore, check_payload, cache_recipe


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(42)
        self.dit = WanVideoDiT(hidden_dim=32, ffn_dim=64, freq_dim=16,
            text_dim=16, in_dim=8, out_dim=2, num_heads=2, num_layers=2,
            condition_channels=6, video_attention_mask_mode='bidirectional').eval()
        self.scheduler = WanContinuousFlowMatchScheduler(shift=3.)
        self.inputs = [torch.randn(1, 2, 2, 4, 8), torch.randn(1, 4, 16),
            torch.ones(1, 4, dtype=torch.bool), torch.randn(1, 2, 1, 4, 8), torch.randn(1, 257, 1280)]
        self.ids = torch.tensor([3, 7, 11, 15])
        self.action = ActionDiT(hidden_dim=16, action_dim=3, ffn_dim=32, text_dim=16,
            freq_dim=16, eps=1e-6, num_heads=2, attn_head_dim=16, num_layers=2)
        self.action.use_gradient_checkpointing = True
        self.mot = MoT({'video': self.dit, 'action': self.action}, mot_checkpoint_mixed_attn=True)
        self.noisy = torch.randn(1, 3, 3)

    def cache(self, mode='first-plus-roi', steps=5, inputs=None, ids=None):
        return video_cache(self.dit, self.scheduler, *(inputs or self.inputs), steps=steps,
            active_override=self.ids if ids is None else ids, conditioning=mode)[0]

    def forward(self, cache, conditioning=None):
        b = cache[0]['k'].shape[0]
        pre = self.action.pre_dit(action_tokens=self.noisy.expand(b, -1, -1),
            timestep=torch.full((b,), 500.), context=self.inputs[1].expand(b, -1, -1),
            context_mask=self.inputs[2].expand(b, -1))
        mask = torch.ones(19, 19, dtype=torch.bool)
        mask[16:, 8:16] = False  # same visibility restriction for both branches
        out = self.mot.forward_action_with_video_cache(action_tokens=pre['tokens'],
            action_freqs=pre['freqs'], action_t_mod=pre['t_mod'],
            action_context_payload={'context': pre['context'], 'mask': pre['context_mask']},
            video_kv_cache=cache, attention_mask=mask, video_seq_len=16,
            action_video_conditioning_mask=conditioning)
        return self.action.post_dit(out, pre)

    def test_original_first_cache_is_immutable_and_aux_is_zero_outside_roi(self):
        first = self.cache('replace', 1)
        refined = self.cache('replace')
        both = self.cache()
        for baseline, final, entry in zip(first, refined, both):
            for key in ('k', 'v'):
                self.assertTrue(torch.equal(entry[key], baseline[key]))
                self.assertTrue(torch.equal(entry['roi_'+key][:, self.ids], final[key][:, self.ids]))
                self.assertEqual(entry['roi_'+key][~entry['roi_mask']].count_nonzero(), 0)
                self.assertNotEqual(entry[key].data_ptr(), entry['roi_'+key].data_ptr())
            self.assertTrue(all(not value.requires_grad for value in entry.values()))

    def test_zero_gate_exact_baseline_and_gradients_then_aux_learns(self):
        baseline = self.forward(self.cache('replace', 1)).detach()
        install(self.action)
        cache = self.cache()
        out = self.forward(cache)
        self.assertTrue(torch.equal(out.detach(), baseline))
        out.square().mean().backward()
        for block in self.action.blocks:
            aux = block.roi_auxiliary
            self.assertGreater(abs(float(aux.gate.grad)), 0)
            self.assertEqual(float(aux.projection.weight.grad.abs().sum()), 0)
            with torch.no_grad(): aux.gate.fill_(.2)
        self.action.zero_grad(set_to_none=True)
        refined = self.forward(cache)
        self.assertFalse(torch.equal(refined.detach(), baseline))
        refined.square().mean().backward()
        self.assertTrue(all(b.roi_auxiliary.projection.weight.grad.abs().sum() > 0 for b in self.action.blocks))
        self.assertTrue(all(p.grad is None for p in self.dit.parameters()))

    def test_auxiliary_nonroi_and_invisible_values_do_not_affect_action(self):
        install(self.action)
        for b in self.action.blocks: b.roi_auxiliary.gate.data.fill_(.3)
        cache = self.cache()
        reference = self.forward(cache).detach()
        for entry in cache:
            for key in ('roi_k', 'roi_v'):
                entry[key][~entry['roi_mask']] = 1000
                entry[key][:, 8:] = -1000  # ROI beyond action-visible frames is also masked
        self.assertTrue(torch.equal(reference, self.forward(cache).detach()))

    def test_empty_roi_and_video_conditioning_dropout_are_finite_and_zero(self):
        aux = ROIAuxiliaryAttention(32, 16, 2)
        aux.gate.data.fill_(.7)
        cache = dict(roi_k=torch.randn(2, 16, 32), roi_v=torch.randn(2, 16, 32),
                     roi_mask=torch.zeros(2, 16, dtype=torch.bool))
        result = aux(torch.randn(2, 3, 32), cache, torch.ones(3, 16, dtype=torch.bool))
        self.assertTrue(torch.isfinite(result).all()); self.assertEqual(result.count_nonzero(), 0)
        base = self.forward(self.cache('replace', 1), torch.tensor([False])).detach()
        install(self.action)
        for block in self.action.blocks: block.roi_auxiliary.gate.data.fill_(.7)
        self.assertTrue(torch.equal(base, self.forward(self.cache(), torch.tensor([False])).detach()))

    def test_batched_dual_cache_keeps_independent_rois(self):
        inputs = [torch.cat([x, x], 0) for x in self.inputs]
        inputs[0][1].mul_(.6)
        ids = [self.ids, torch.tensor([2, 6])]
        batched = self.cache(inputs=inputs, ids=ids)
        for i in range(2):
            single = self.cache(inputs=[x[i:i+1] for x in inputs], ids=ids[i])
            for a, b in zip(batched, single):
                for key in a: self.assertTrue(torch.equal(a[key][i:i+1], b[key]))

    def test_auxiliary_microbatch_gradients_match_independent_samples(self):
        install(self.action)
        for block in self.action.blocks: block.roi_auxiliary.gate.data.fill_(.2)
        inputs = [torch.cat([x, x], 0) for x in self.inputs]
        inputs[0][1].mul_(.7)
        cache = self.cache(inputs=inputs, ids=[self.ids, torch.tensor([2, 6])])
        self.forward(cache).square().mean().backward()
        expected = [p.grad.clone() for p in self.action.parameters()]
        self.action.zero_grad(set_to_none=True)
        for i in range(2):
            sample = [{k: v[i:i+1] for k, v in entry.items()} for entry in cache]
            (self.forward(sample).square().mean() / 2).backward()
        for grad, p in zip(expected, self.action.parameters()):
            torch.testing.assert_close(grad, p.grad, atol=3e-5, rtol=3e-5)

    def test_zero_gate_bfloat16_autocast(self):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            baseline = self.forward(self.cache('replace', 1)).detach()
            install(self.action)
            actual = self.forward(self.cache()).detach()
        self.assertTrue(torch.equal(actual, baseline))

    def test_checkpoint_recomputation_binds_each_forward_cache_and_layer(self):
        install(self.action)
        for b in self.action.blocks: b.roi_auxiliary.gate.data.fill_(.3)
        caches = [self.cache(), self.cache(ids=torch.tensor([2, 6]))]
        loss = sum(self.forward(c).square().mean() for c in caches)
        loss.backward()
        expected = [p.grad.clone() for p in self.action.parameters()]
        self.action.zero_grad(set_to_none=True)
        self.action.use_gradient_checkpointing = False
        self.mot.mot_checkpoint_mixed_attn = False
        for c in caches: self.forward(c).square().mean().backward()
        for grad, p in zip(expected, self.action.parameters()):
            torch.testing.assert_close(grad, p.grad, atol=1e-6, rtol=1e-5)

    def test_auxiliary_checkpoint_roundtrip_and_legacy_recipe(self):
        install(self.action)
        self.action.blocks[0].roi_auxiliary.gate.data.fill_(.2)
        head = torch.nn.Linear(4, 4)
        model = SimpleNamespace(video_expert=self.dit, action_expert=self.action,
            proprio_encoder=torch.nn.Linear(4, 16), staged_conditioning='first-plus-roi')
        payload = snapshot(model, head, 'B', 'action', 3)
        check_payload(payload, 'B', 'action')
        expected = self.forward(self.cache()).detach()
        self.action.blocks[0].roi_auxiliary.gate.data.fill_(2)
        restore(model, head, payload, 'B', 'action')
        self.assertTrue(torch.equal(expected, self.forward(self.cache()).detach()))
        with self.assertRaises(ValueError): check_payload(payload, 'A', 'action')
        with self.assertRaises(ValueError): check_payload({**payload, 'stage': 'video'}, 'B')
        legacy = dict(format='gazewam_staged_v1', variant='B', stage='video',
                      cache_recipe=cache_recipe(), roi_head={'x': torch.ones(1)})
        check_payload(legacy, 'B', 'video')

    def test_unpatched_external_backend_fails_before_model_load(self):
        from training.vpp2_staged.models import build_action
        payload = dict(format='gazewam_staged_v1', variant='B', stage='video',
                       cache_recipe=cache_recipe(), roi_head={'x': torch.ones(1)})
        self.assertTrue(MoT.supports_roi_auxiliary_cache)
        with patch.object(MoT, 'supports_roi_auxiliary_cache', False), \
                patch('training.vpp2_adapt.core.build') as build:
            with self.assertRaisesRegex(RuntimeError, 'VPP2_REPO'):
                build_action('B', payload, 'first-plus-roi')
            build.assert_not_called()


if __name__ == '__main__': unittest.main()
