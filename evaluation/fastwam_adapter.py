"""Official uncond FastWAM LIBERO checkpoint, sigma shift 5, 10 denoising steps."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from wam_common import proprio, denormalize, images


class Policy:
    def __init__(self, checkpoint):
        self.checkpoint = str(Path(checkpoint).resolve())
        root = Path(__file__).resolve().parents[2]
        models = root.parent/'models'
        with initialize_config_dir(config_dir=str(root/'FastWAM/configs'), version_base=None):
            cfg = compose(config_name='sim_libero')
        cfg.model.model_id = str(models/'Wan2.2-TI2V-5B')
        cfg.model.tokenizer_model_id = str(models/'Wan2.1-tokenizer')
        cfg.model.redirect_common_files = False
        self.model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
        payload = self.model.load_checkpoint(self.checkpoint)
        # Official loading is non-strict; verify we did not leave any trained weights random.
        self.model.mot.load_state_dict(payload['mot'], strict=True)
        if self.model.proprio_encoder is not None:
            self.model.proprio_encoder.load_state_dict(payload['proprio_encoder'], strict=True)
        del payload
        self.model = self.model.to('cuda').eval()
        self.processor = instantiate(cfg.data.train.processor).eval()
        stats = Path(self.checkpoint).with_name('libero_uncond_2cam224_dataset_stats.json')
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
        self.horizon = int(cfg.data.train.num_frames)-1
        self.seed = 42

    def metadata(self):
        return dict(model='fastwam', checkpoint=self.checkpoint, replan=10, action_horizon=self.horizon,
                    preprocessing='official_PIL_bilinear_center_crop_224x224_per_camera',
                    sigma_shift=5.0, num_inference_steps=10, compile_action_infer=True,
                    parameter_dtypes=sorted({str(p.dtype) for p in self.model.parameters()}))

    def reset(self, seed):
        from fastwam.utils.pytorch_utils import set_global_seed
        self.seed = int(seed)
        set_global_seed(self.seed, get_worker_init_fn=False)

    @torch.no_grad()
    def infer(self, request):
        views = images(request['observation'])
        def resize(im):
            im = Image.fromarray(im)
            w, h = im.size
            scale = max(224/w, 224/h)
            im = im.resize((round(w*scale), round(h*scale)), Image.BILINEAR)
            w, h = im.size
            left, top = max((w-224)//2, 0), max((h-224)//2, 0)
            return np.asarray(im.crop((left, top, left+224, top+224)))
        rgb = np.concatenate([resize(views['image']), resize(views['wrist_image'])], axis=1)
        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device='cuda', dtype=self.model.torch_dtype)
        x = x*(2.0/255.0)-1.0
        pred = self.model.infer_action(prompt=DEFAULT_PROMPT.format(task=request['task']), input_image=x,
            action_horizon=self.horizon, proprio=proprio(request['observation'], self.processor),
            negative_prompt='', text_cfg_scale=1.0, num_inference_steps=10, sigma_shift=5.0,
            seed=self.seed, rand_device='cpu', tiled=False, compile_action_infer=True)
        return denormalize(pred['action'], self.processor)
