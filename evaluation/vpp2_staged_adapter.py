"""Staged checkpoint policy; uses the SAME sparse-cache builder as Action training."""
from pathlib import Path
import torch
from hydra.utils import instantiate

from vpp2_adapt_adapter import Policy as JointPolicy
from training.vpp2_staged.models import build_action, check_payload
from training.vpp2_adapt.core import WEIGHTS
from vpp2.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json


class Policy(JointPolicy):
    def __init__(self, checkpoint):
        torch.set_num_threads(8)
        self.checkpoint = str(Path(checkpoint).resolve())
        payload = torch.load(self.checkpoint, map_location='cpu', weights_only=False, mmap=True)
        self.variant, self.step = payload['variant'], payload['step']
        check_payload(payload, self.variant, 'action')
        self.cache_recipe = dict(payload['cache_recipe'])
        self.model, self.roi_head, self.cache, cfg = build_action(self.variant, payload)
        self.model.eval().requires_grad_(False)
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(WEIGHTS / 'libero/dataset_stats.json')))
        self.seed = 42
        self.contexts = {}

    @property
    def calls(self):
        # Inherited infer checks exactly one cache CONSTRUCTION per action plan.
        return self.cache.calls

    def metadata(self):
        result = super().metadata()
        result.update(training='staged', video_forwards=1 if self.variant == 'A' else 5,
                      video_full_forwards=1, video_roi_forwards=0 if self.variant == 'A' else 4,
                      cache_recipe=self.cache_recipe)
        return result
