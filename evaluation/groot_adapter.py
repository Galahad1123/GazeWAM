import numpy as np

class Policy:
    def __init__(self, checkpoint):
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
        from gr00t.data.embodiment_tags import EmbodimentTag
        self.checkpoint = checkpoint
        self.policy = Gr00tSimPolicyWrapper(Gr00tPolicy(embodiment_tag=EmbodimentTag.LIBERO_PANDA,
                                                      model_path=checkpoint,device='cuda',strict=True))

    def metadata(self):
        return dict(model='groot',checkpoint=self.checkpoint,preprocessing='official_gr00t',replan=8)

    def reset(self, seed):
        import random
        import torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.policy.reset()

    def infer(self, request):
        obs = request['observation']
        q = obs['robot0_eef_quat']
        w = np.clip(q[3],-1,1)
        den = np.sqrt(1-w*w)
        axis = np.zeros(3) if den < 1e-8 else q[:3]*2*np.arccos(w)/den
        values = np.concatenate([obs['robot0_eef_pos'],axis])
        element = {'video.image':np.ascontiguousarray(obs['agentview_image'][::-1,::-1])[None,None],
                   'video.wrist_image':np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])[None,None],
                   'annotation.human.action.task_description':[request['task']]}
        names = ['x','y','z','roll','pitch','yaw']
        for key, value in zip(names, values):
            element['state.'+key] = np.array([[[value]]],np.float32)
        element['state.gripper'] = obs['robot0_gripper_qpos'].astype(np.float32)[None,None]
        output, _ = self.policy.get_action(element)
        actions = np.concatenate([output['action.'+k][0] for k in names+['gripper']],axis=-1)
        actions[:,-1] = -np.sign(2*actions[:,-1]-1)
        return actions
