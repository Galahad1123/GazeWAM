"""VPP2 official LIBERO action/video checkpoint inference configuration."""
from pathlib import Path
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from vpp2.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from vpp2.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from vpp2.libero.eval_helpers import compose_libero_camera_views
from wam_common import proprio, denormalize, images


class Policy:
    def __init__(self, checkpoint):
        self.checkpoint = str(Path(checkpoint).resolve())
        root = Path(__file__).resolve().parents[2]
        assets = root.parent/'models/VPP2/checkpoints'
        cfg = OmegaConf.load(root/'video-prediction-policy-2/configs/libero/train_action.yaml')
        cfg.model.model_id = str(assets/'Wan2.1-I2V-14B-480P')
        cfg.model.tokenizer_model_id = str(assets/'Wan2.1-I2V-14B-480P/google/umt5-xxl')
        cfg.model.dit_checkpoint_path = str(assets/'libero/video_step010000.pt')
        cfg.model.load_text_encoder = True
        cfg.model.tokenizer_max_len = 128
        cfg.model.skip_dit_load_from_pretrain = True
        cfg.model.action_dit_pretrained_path = None
        self.model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
        self.model.load_checkpoint(self.checkpoint, video_checkpoint_override=cfg.model.dit_checkpoint_path)
        self.model = self.model.to('cuda').eval()
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(assets/'libero/dataset_stats.json')))
        self.num_video_frames = (int(cfg.data.train.num_frames)-1)//int(cfg.data.train.action_video_freq_ratio)+1
        self.seed = 42

    def metadata(self):
        return dict(model='vpp2', checkpoint=self.checkpoint, replan=10, action_horizon=32,
                    preprocessing='official_training_exact', sigma_shift=5.0,
                    num_inference_steps=10, video_seed_offset=1, num_video_frames=self.num_video_frames,
                    parameter_dtypes=sorted({str(p.dtype) for p in self.model.parameters()}))

    def reset(self, seed):
        from vpp2.utils.pytorch_utils import set_global_seed
        self.seed = int(seed)
        set_global_seed(self.seed, get_worker_init_fn=False)

    @torch.no_grad()
    def infer(self, request):
        rgb = compose_libero_camera_views(images(request['observation']), concatenation='horizontal',
            image_shapes=[meta['shape'] for meta in self.processor.shape_meta['images']],
            num_cameras=2, preprocess_mode='training_exact')
        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device='cuda', dtype=self.model.torch_dtype)
        x = x*(2.0/255.0)-1.0
        pred = self.model.infer_action(prompt=DEFAULT_PROMPT.format(task=request['task']), input_image=x,
            action_horizon=32, proprio=proprio(request['observation'], self.processor),
            negative_prompt='', text_cfg_scale=1.0, num_inference_steps=10, sigma_shift=5.0,
            seed=self.seed, video_seed=self.seed+1, rand_device='cpu', tiled=False,
            num_video_frames=self.num_video_frames)
        return denormalize(pred['action'], self.processor)
