import numpy as np

class Policy:
    def __init__(self, checkpoint):
        from openpi.training import config
        from openpi.policies import policy_config
        self.checkpoint = checkpoint
        self.policy = policy_config.create_trained_policy(config.get_config('pi05_libero'), checkpoint)
        self.wrist_mode = 'black'

    def metadata(self):
        return dict(model='pi05', checkpoint=self.checkpoint, preprocessing='official_openpi', replan=5,
                    backend='JAX', checkpoint_load_dtype='bfloat16', wrist_mode=self.wrist_mode)

    def reset(self, seed):
        import jax
        self.policy._rng = jax.random.key(seed)

    def infer(self, request):
        from openpi_client import image_tools
        obs = request['observation']
        def image(key):
            im = np.ascontiguousarray(obs[key][::-1,::-1])
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(im,224,224))
        q = obs['robot0_eef_quat']
        w = np.clip(q[3],-1,1)
        den = np.sqrt(1-w*w)
        axis = np.zeros(3) if den < 1e-8 else q[:3]*2*np.arccos(w)/den
        return self.policy.infer({
            'observation/image':image('agentview_image'),
            'observation/wrist_image':image('robot0_eye_in_hand_image'),
            'observation/state':np.concatenate([obs['robot0_eef_pos'],axis,obs['robot0_gripper_qpos']]),
            'prompt':request['task'],
        })['actions']


def invalidate_wrist(inputs):
    inputs = dict(inputs)
    inputs['image_mask'] = dict(inputs['image_mask'])
    inputs['image_mask']['left_wrist_0_rgb'] = np.False_
    return inputs


class MaskPolicy(Policy):
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        transform = self.policy._input_transform
        self.policy._input_transform = lambda obs: invalidate_wrist(transform(obs))
        self.wrist_mode = 'mask'
