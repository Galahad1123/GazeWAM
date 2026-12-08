"""Read only the conditioning RGB and action targets used by this benchmark."""
import h5py
import torch
import torch.nn.functional as F


def load_action_sample(dataset, index):
    row, start = dataset.locate(int(index))
    with h5py.File(dataset.root / row["path"], "r") as handle:
        rgb = torch.from_numpy(handle["rgb"][start:start + 1]).permute(0, 3, 1, 2).float() / 255
        action = torch.from_numpy(handle["action_sim"][start:start + dataset.action_horizon]).float()
        state = torch.from_numpy(handle["proprio"][start:start + 1]).float()
    rgb = F.interpolate(rgb, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    video = (torch.cat([rgb, rgb], dim=-1) * 2 - 1).clamp(-1, 1).permute(1, 0, 2, 3).contiguous()
    action[:, -1] = (1 - action[:, -1]) / 2
    prompt = "A video recorded from a robot's point of view executing the following instruction: " + row["language"]
    context, context_mask = dataset._context(prompt)
    return dict(
        video=video,
        video_num_frames=dataset.video_frames,
        action=dataset._norm(action, "action"),
        proprio=dataset._norm(state, "state"),
        context=context,
        context_mask=context_mask,
        image_is_pad=torch.zeros(1, dtype=torch.bool),
        action_is_pad=torch.zeros(dataset.action_horizon, dtype=torch.bool),
        proprio_is_pad=torch.zeros(1, dtype=torch.bool),
    )
