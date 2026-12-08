"""Shared LIBERO state/normalization bridge used by the Wan policy adapters."""
import numpy as np
import torch


def proprio(obs, processor):
    q = np.asarray(obs['robot0_eef_quat'])
    w = np.clip(q[3], -1, 1)
    den = np.sqrt(1-w*w)
    axis = np.zeros(3) if den < 1e-8 else q[:3]*2*np.arccos(w)/den
    state = np.concatenate([obs['robot0_eef_pos'], axis, obs['robot0_gripper_qpos']]).astype(np.float32)
    key = processor.shape_meta['state'][0]['key']
    batch = {'state': {key: torch.as_tensor(state).unsqueeze(0)}}
    return processor.normalizer.forward(processor.action_state_transform(batch))['state'][key]


def denormalize(action, processor):
    if action.ndim == 2:
        action = action.unsqueeze(0)
    key = processor.shape_meta['action'][0]['key']
    action = processor.normalizer.normalizers['action'][key].backward(action.float().cpu()).numpy()[0]
    action[..., -1] = np.sign(-(action[..., -1]*2-1))
    return action


def images(obs):
    return {'image': np.ascontiguousarray(obs['agentview_image'][::-1, ::-1]),
            'wrist_image': np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1, ::-1])}
