"""Video supervision and first-frame-only Action samples, with explicit ROI labels."""
import h5py
import numpy as np
import torch
from torch.nn import functional as F

from gazewam.paths import FOCUS_DATASET
from training.vpp2_focus.dataset import FocusVideoDataset

KEYS = ('video', 'video_num_frames', 'action', 'proprio', 'context', 'context_mask',
        'image_is_pad', 'action_is_pad', 'proprio_is_pad')


class Dataset(FocusVideoDataset):
    def __init__(self, variant, stage):
        super().__init__(FOCUS_DATASET, split='all', eligible_only=False)
        self.variant, self.stage = variant, stage
        if len(self.episodes) != 500:
            raise ValueError('Expected the complete 500-episode LIBERO-10 training dataset')

    def __getitem__(self, index):
        row, start = self.locate(index)
        if self.stage == 'video':
            sample = super().__getitem__(index)
            sample = {k: sample[k] for k in KEYS}
            if self.variant == 'A':
                sample['video'] = sample['video'][..., :224].contiguous()
            else:
                with h5py.File(self.root / row['path'], 'r') as f:
                    boxes = f['focus_box_xyxy'][np.arange(start, start + 65, 4)]
                    h, w = f['rgb'].shape[1:3]
                target = np.array([boxes[:, 0].min() / w, boxes[:, 1].min() / h,
                                   boxes[:, 2].max() / w, boxes[:, 3].max() / h], np.float32)
                if not np.isfinite(target).all() or not (target[:2] < target[2:]).all():
                    raise ValueError('Invalid ROI label')
                sample['roi_target'] = torch.from_numpy(target.clip(0, 1))
            return sample
        # Never read future video, focus pixels or ROI annotations during Action
        # training. Ground-truth actions remain the flow-matching supervision.
        with h5py.File(self.root / row['path'], 'r') as f:
            rgb = torch.from_numpy(f['rgb'][start].copy()).permute(2, 0, 1).float()[None] / 255
            action = torch.from_numpy(f['action_sim'][start:start + 32]).float()
            state = torch.from_numpy(f['proprio'][start:start + 1]).float()
        rgb = F.interpolate(rgb, (224, 224), mode='bilinear', align_corners=False, antialias=True)
        if self.variant == 'B':
            rgb = torch.cat([rgb, rgb], -1)
        action[:, -1] = (1 - action[:, -1]) / 2
        prompt = "A video recorded from a robot's point of view executing the following instruction: " + row['language']
        context, mask = self._context(prompt)
        return dict(video=(rgb[0] * 2 - 1)[:, None].contiguous(), video_num_frames=17,
                    action=self._norm(action, 'action'), proprio=self._norm(state, 'state'),
                    context=context, context_mask=mask, image_is_pad=torch.zeros(1, dtype=torch.bool),
                    action_is_pad=torch.zeros(32, dtype=torch.bool), proprio_is_pad=torch.zeros(1, dtype=torch.bool))
