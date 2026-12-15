"""Real small Wan/MoT numerical tests; no pretrained downloads or CUDA required."""
import copy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/vpp2/src'))
from vpp2.models.wan21_14b.wan_video_dit import WanVideoDiT
from vpp2.models.wan21_14b.mot import MoT
from vpp2.models.wan21_14b.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from training.vpp2_staged.cache import video_cache, focus_indices, predict_box
from training.vpp2_staged.models import CACHE_RECIPE, check_payload


class StagedCacheTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(42)
        self.dit = WanVideoDiT(hidden_dim=32, ffn_dim=64, freq_dim=16,
                              text_dim=16, in_dim=8, out_dim=2, num_heads=2,
                              num_layers=2, condition_channels=6,
                              video_attention_mask_mode='bidirectional').eval()
        self.scheduler = WanContinuousFlowMatchScheduler(shift=3.)
        self.x = torch.randn(1, 2, 2, 4, 8)
        self.context = torch.randn(1, 4, 16)
        self.mask = torch.ones(1, 4, dtype=torch.bool)
        self.condition = torch.randn(1, 2, 1, 4, 8)
        self.clip = torch.randn(1, 257, 1280)

    def cached(self, steps, ids=None):
        return video_cache(self.dit, self.scheduler, self.x.clone(), self.context,
                           self.mask, self.condition, self.clip, steps=steps, active_override=ids)

    @torch.no_grad()
    def full_reference(self, steps):
        # Independent official MoT path, rather than the sparse forward implementation.
        mot = MoT({'video': self.dit, 'action': copy.deepcopy(self.dit)}, mot_checkpoint_mixed_attn=False).eval()
        latents = self.x.clone()
        ts, deltas = self.scheduler.build_inference_schedule(steps, latents.device, latents.dtype, shift_override=3.)
        for index, (t, delta) in enumerate(zip(ts, deltas)):
            pre = self.dit.pre_dit(x=latents, timestep=t.reshape(1), context=self.context,
                    context_mask=self.mask, condition_latents=self.condition, clip_fea=self.clip)
            n = pre['tokens'].shape[1]
            cache, tokens = mot.prefill_video_cache(pre['tokens'], pre['freqs'], pre['t_mod'],
                    {'context': pre['context'], 'mask': pre['context_mask']},
                    torch.ones(n, n, dtype=torch.bool), return_final_tokens=True)
            if index + 1 < steps:
                latents = self.scheduler.step(self.dit.post_dit(tokens, pre), delta, latents)
        return cache

    def test_single_pass_matches_official_mot_cache(self):
        actual, trace = self.cached(1)
        expected = self.full_reference(1)
        for a, b in zip(actual, expected):
            for key in ('k', 'v'):
                torch.testing.assert_close(a[key], b[key], atol=2e-5, rtol=2e-5)
                self.assertFalse(a[key].requires_grad)
        self.assertEqual(trace['forwards'], 1)

    def test_batched_full_cache_matches_independent_samples(self):
        values = [self.x, self.context, self.mask, self.condition, self.clip]
        batched = [torch.cat([x, x], dim=0) for x in values]
        batched[0][1].mul_(.7)
        cache, report = video_cache(self.dit, self.scheduler, *batched, steps=1)
        for i in range(2):
            reference, _ = video_cache(self.dit, self.scheduler, *(x[i:i+1] for x in batched), steps=1)
            for a, b in zip(cache, reference):
                for key in ('k', 'v'):
                    torch.testing.assert_close(a[key][i:i+1], b[key], atol=2e-5, rtol=2e-5)
        self.assertEqual(report['batch_size'], 2)

    def test_batched_sparse_cache_preserves_distinct_rois(self):
        values = [self.x, self.context, self.mask, self.condition, self.clip]
        batched = [torch.cat([x, x], dim=0) for x in values]
        batched[0][1].mul_(.7)
        ids = [torch.tensor([3, 7]), torch.tensor([2, 6, 10, 14])]
        cache, report = video_cache(self.dit, self.scheduler, *batched, steps=5, active_override=ids)
        for i in range(2):
            reference, _ = video_cache(self.dit, self.scheduler, *(x[i:i+1] for x in batched),
                                       steps=5, active_override=ids[i])
            for a, b in zip(cache, reference):
                for key in ('k', 'v'):
                    self.assertTrue(torch.equal(a[key][i:i+1], b[key]))
        self.assertEqual(report['batch_size'], 2)
        self.assertEqual(report['forwards'], 10)
        self.assertEqual([r['trace'][1]['active_tokens'] for r in report['per_sample']], [2, 4])

    def test_full_focus_stress_still_runs_predictor(self):
        class Head(torch.nn.Module):
            def forward(self, k, v): return torch.tensor([[.3, .4, .6, .7]])
        with patch('training.vpp2_staged.cache.focus_indices', return_value=torch.tensor([3, 7])) as select:
            _, report = video_cache(self.dit, self.scheduler, self.x, self.context, self.mask,
                                     self.condition, self.clip, head=Head(), steps=5, full_focus=True)
            torch.testing.assert_close(select.call_args.args[0], torch.tensor([[0., 0., 1., 1.]]))
        self.assertTrue(report['full_focus_stress'])
        self.assertIsNotNone(report['roi_box'])

    def test_real_action_microbatch_gradients_match_sample_accumulation(self):
        from vpp2.models.wan21_14b.action_dit import ActionDiT
        action = ActionDiT(hidden_dim=16, action_dim=3, ffn_dim=32, text_dim=16,
                           freq_dim=16, eps=1e-6, num_heads=2, attn_head_dim=16, num_layers=2)
        model = MoT({'video': self.dit, 'action': action}, mot_checkpoint_mixed_attn=False)
        batched = [torch.cat([x, x], dim=0) for x in
                   (self.x, self.context, self.mask, self.condition, self.clip)]
        batched[0][1].mul_(.7)
        cache, _ = video_cache(self.dit, self.scheduler, *batched, steps=5,
                               active_override=[torch.tensor([3, 7]), torch.tensor([2, 6, 10, 14])])
        noisy = torch.randn(2, 3, 3)
        target = torch.randn_like(noisy)
        times = torch.tensor([350., 750.])
        def loss(ids):
            pre = action.pre_dit(action_tokens=noisy[ids], timestep=times[ids],
                                 context=batched[1][ids], context_mask=batched[2][ids])
            tokens = model.forward_action_with_video_cache(
                action_tokens=pre['tokens'], action_freqs=pre['freqs'], action_t_mod=pre['t_mod'],
                action_context_payload={'context': pre['context'], 'mask': pre['context_mask']},
                video_kv_cache=[{k: v[ids] for k, v in entry.items()} for entry in cache],
                attention_mask=torch.ones(19, 19, dtype=torch.bool), video_seq_len=16)
            return (action.post_dit(tokens, pre) - target[ids]).square().mean()
        whole = loss(slice(None)); whole.backward()
        gradients = [p.grad.clone() for p in action.parameters()]
        action.zero_grad(set_to_none=True)
        total = 0.
        for i in range(2):
            value = loss(slice(i, i + 1)) / 2
            total += float(value.detach()); value.backward()
        self.assertAlmostEqual(float(whole.detach()), total, places=5)
        for expected, p in zip(gradients, action.parameters()):
            torch.testing.assert_close(p.grad, expected, atol=3e-5, rtol=3e-5)
        self.assertTrue(all(p.grad is None for p in self.dit.parameters()))

    def test_all_active_five_pass_matches_full_denoising(self):
        actual, trace = self.cached(5, torch.arange(16))
        expected = self.full_reference(5)
        for a, b in zip(actual, expected):
            for key in ('k', 'v'):
                torch.testing.assert_close(a[key], b[key], atol=3e-5, rtol=3e-5)
        self.assertEqual([x['active_tokens'] for x in trace['trace']], [16] * 5)

    def test_sparse_refresh_preserves_every_unselected_k_and_v(self):
        first, _ = self.cached(1)
        ids = torch.tensor([3, 7, 11, 15])
        lengths = []
        handle = self.dit.blocks[0].register_forward_pre_hook(lambda m, a: lengths.append(a[0].shape[1]))
        try: final, trace = self.cached(5, ids)
        finally: handle.remove()
        inactive = torch.ones(16, dtype=torch.bool); inactive[ids] = False
        for a, b in zip(first, final):
            for key in ('k', 'v'):
                self.assertTrue(torch.equal(a[key][:, inactive], b[key][:, inactive]))
                self.assertFalse(torch.equal(a[key][:, ids], b[key][:, ids]))
        self.assertEqual(lengths, [16, 4, 4, 4, 4])  # real block input sizes, not just trace claims
        self.assertEqual(trace['forwards'], 5)

    def test_focus_only_mapping_including_condition_frame(self):
        box = torch.tensor([[.2, .3, .5, .7]])
        ids = focus_indices(box)
        grid = torch.zeros(5 * 14 * 28, dtype=torch.bool); grid[ids] = True
        grid = grid.reshape(5, 14, 28)
        self.assertFalse(grid[:, :, :14].any())
        self.assertTrue(grid[0, :, 14:].any())
        self.assertTrue(torch.equal(grid[0], grid[4]))
        self.assertLess(len(ids), 980)

    def test_restores_model_methods_and_mode_on_failure(self):
        original = self.dit.forward
        attention = self.dit.blocks[0].self_attn.forward
        self.dit.train(); self.dit.use_gradient_checkpointing = True
        with patch.object(self.dit, 'head', torch.nn.Identity()):
            with self.assertRaises(TypeError): self.cached(1)
        self.assertEqual(self.dit.forward, original)
        self.assertEqual(self.dit.blocks[0].self_attn.forward, attention)
        self.assertTrue(self.dit.training)
        self.assertTrue(self.dit.use_gradient_checkpointing)

    def test_head_gradients_do_not_reach_video_features(self):
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.proj = torch.nn.Linear(4, 4)
            def forward(self, k, v): return self.proj((k + v).mean(1))
        head = Head()
        k = torch.randn(1, 6, 4, requires_grad=True)
        v = torch.randn(1, 6, 4, requires_grad=True)
        predict_box(head, k, v).square().mean().backward()
        self.assertIsNone(k.grad); self.assertIsNone(v.grad)
        self.assertGreater(head.proj.weight.grad.abs().sum(), 0)

    def test_rejects_wrong_checkpoint_stage_variant_and_missing_head(self):
        payload = dict(format='gazewam_staged_v1', variant='B', stage='video',
                       cache_recipe=dict(CACHE_RECIPE), roi_head={'query': torch.ones(1)})
        check_payload(payload, 'B', 'video')
        for variant, stage in [('A', 'video'), ('B', 'action')]:
            with self.assertRaises(ValueError): check_payload(payload, variant, stage)
        with self.assertRaises(ValueError): check_payload({**payload, 'roi_head': None}, 'B')

    def test_action_hook_uses_same_cache_and_keeps_proprio_out_of_video(self):
        from training.vpp2_staged.cache import ActionCache
        original = lambda **kw: None
        model = SimpleNamespace(mot=SimpleNamespace(use_video_tokens=False, use_fixed_video_layers=None),
                _build_frozen_video_cache=original, video_expert=self.dit,
                infer_video_scheduler=self.scheduler, train_video_scheduler=self.scheduler,
                action_visible_video_frames=3,
                _build_mot_attention_mask=lambda **kw: kw)
        head = object()
        route = ActionCache(model, 'B', head)
        entries = [dict(k=torch.zeros(1, 1960, 4), v=torch.zeros(1, 1960, 4))]
        text = torch.randn(1, 129, 16)
        with patch('training.vpp2_staged.cache.video_cache', return_value=(entries, {'forwards': 5})) as cached:
            result, mask, seq = model._build_frozen_video_cache(
                latents=torch.zeros(1, 16, 5, 28, 56), timestep_video=torch.tensor([1000.]),
                context=text, context_mask=torch.ones(1, 129, dtype=torch.bool),
                condition_latents=None, clip_fea=None, action_seq_len=32)
            self.assertIs(result, entries)
            self.assertEqual(seq, 1960)
            self.assertEqual(mask['action_visible_video_frames'], 3)
            self.assertTrue(torch.equal(cached.call_args.args[3], text[:, :128]))
            self.assertEqual(cached.call_args.kwargs['steps'], 5)
            self.assertIs(cached.call_args.kwargs['head'], head)
        self.assertEqual(route.calls, 1)
        route.close()
        self.assertIs(model._build_frozen_video_cache, original)

    def test_staged_resume_rejects_recipe_or_world_size_changes(self):
        from training.vpp2_staged.run import validate_resume
        recipe = dict(world_size=4, stage='video', variant='B', global_batch=16)
        saved = dict(resume_format='gazewam_staged_resume_v1', recipe=recipe, rank_rng=[{}] * 4)
        validate_resume(saved, recipe)
        with self.assertRaisesRegex(ValueError, 'world_size'):
            validate_resume(saved, {**recipe, 'world_size': 2})
        with self.assertRaisesRegex(ValueError, 'stage'):
            validate_resume(saved, {**recipe, 'stage': 'action'})

    def test_four_gpu_check_is_one_variant_and_serial_stages(self):
        from training.vpp2_staged.check import commands
        args = SimpleNamespace(gpus='0,1,2,3', variant='B', global_batch=16, steps=2, skip_resume=False)
        plans = commands(args, Path('/tmp/staged-test-placeholder'))
        self.assertEqual([p[0] for p in plans], ['video_initial', 'video_resume', 'action_initial', 'action_resume'])
        for _, command in plans:
            self.assertEqual(command[command.index('--variant') + 1], 'B')
            self.assertEqual(command[command.index('--gpus') + 1], '0,1,2,3')


if __name__ == '__main__':
    unittest.main()
