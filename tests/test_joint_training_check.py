import unittest
from unittest.mock import patch
import subprocess
import sys
try:
    import torch
except ImportError:
    torch = None
from gazewam.check_joint_training import audit_trainability


class LauncherExitTests(unittest.TestCase):
    def test_forward_training_exit_code(self):
        from gazewam import cli
        with patch.object(sys, 'argv', ['gazewam', 'policy', '-m', 'gazewam.check_joint_training']), \
             patch.object(cli, 'run', side_effect=subprocess.CalledProcessError(2, ['python'])), \
             self.assertRaises(SystemExit) as raised:
            cli.main()
        self.assertEqual(raised.exception.code, 2)


@unittest.skipIf(torch is None, 'Run with the policy environment for parameter audits')
class JointTrainabilityTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Module()
        self.model.video_expert = torch.nn.Module()
        self.model.video_expert.base = torch.nn.Parameter(torch.ones(2), requires_grad=False)
        self.model.video_expert.lora_A = torch.nn.Parameter(torch.ones(2))
        self.model.video_expert.lora_B = torch.nn.Parameter(torch.zeros(2))
        self.model.action_expert = torch.nn.Linear(2, 2)
        self.model.proprio_encoder = torch.nn.Linear(2, 2)
        self.model.vae = torch.nn.Linear(2, 2).requires_grad_(False)
        self.vp = [p for n, p in self.model.video_expert.named_parameters() if 'lora_' in n]
        self.ap = list(self.model.action_expert.parameters()) + list(self.model.proprio_encoder.parameters())

    def test_exact_joint_scope(self):
        result = audit_trainability(self.model, self.vp, self.ap)
        self.assertTrue(result['action_dit_fully_trainable'])
        self.assertEqual(result['action_dit_parameters'], 6)
        self.assertEqual(result['video_lora_parameters'], 4)

    def test_reject_partial_action_training(self):
        self.model.action_expert.bias.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, 'Every Action'):
            audit_trainability(self.model, self.vp, self.ap)

    def test_reject_omitted_or_duplicate_optimizer_parameters(self):
        for ap in (self.ap[:-1], self.ap + self.ap[:1]):
            with self.subTest(count=len(ap)), self.assertRaisesRegex(ValueError, 'coverage'):
                audit_trainability(self.model, self.vp, ap)

    def test_reject_unfrozen_video_backbone(self):
        self.model.video_expert.base.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, 'all and only'):
            audit_trainability(self.model, self.vp, self.ap)

    def test_reject_unexpected_trainable_encoder(self):
        self.model.vae.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            audit_trainability(self.model, self.vp, self.ap)


if __name__ == '__main__':
    unittest.main()
