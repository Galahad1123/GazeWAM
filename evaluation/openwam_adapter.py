"""OpenWAM VTA planner with its official streaming VAE and real executed history."""
import os
from pathlib import Path
import numpy as np
import torch


class Policy:
    def __init__(self, checkpoint):
        os.environ['OPEN_WAM_LOCAL_PATHS'] = str(Path(__file__).with_name('openwam_local_paths.yaml'))
        from open_wam.evals.libero_policy_runtime import LiberoPolicyLoadOptions, load_libero_policy_runtime
        self.checkpoint = str(Path(checkpoint).resolve())
        self.runtime = load_libero_policy_runtime(LiberoPolicyLoadOptions(
            config=Path(self.checkpoint).parent/'resolved_config.yaml', checkpoint=self.checkpoint,
            merge_checkpoint_runtime_config=True, set_overrides=(), source='GazeWAM LIBERO client',
            checkpoint_error='OpenWAM checkpoint required', raw_window_frames=None,
            startup_model_obs_frames=1, startup_env_init_steps=10, inference_window_size=None,
            rollout_frame_chunk_size=None, action_only_rollout=False, policy_action_route='native',
            execute_action_steps=16, execute_frame_chunk_size=None, frontend_encode_mode='lingbot_streaming_vae',
            reset_policy_state_each_chunk=False, runtime_device='cuda', action_device='cuda',
            frontend_device='cuda', decode_device='cuda', allow_deprecated_libero_config=False,
            allow_deprecated_frontend_encode_mode=False))
        self.reset(42)

    def metadata(self):
        return dict(model='openwam', checkpoint=self.checkpoint, replan=16,
                    preprocessing='official_libero_streaming_vae_128x256',
                    video_num_inference_steps=20, action_num_inference_steps=20,
                    guidance_scale=5.0, action_guidance_scale=1.0,
                    parameter_dtypes=sorted({str(p.dtype) for p in self.runtime.pipeline.parameters()}))

    def reset(self, seed):
        from open_wam.utils import seed_everywhere
        self.seed = int(seed)
        seed_everywhere(self.seed)
        self.planner = self.session = self.anchor = None
        self.control_steps = 0

    @torch.inference_mode()
    def infer(self, request):
        from open_wam.evals.libero_policy_planner import LiberoPolicyPlanner
        from open_wam.evals.libero_policy_rollout import LiberoPolicyEpisodeOptions
        from open_wam.evals.libero_episode_artifacts import LiberoEpisodeArtifacts
        from open_wam.runtime.planning_contracts import PlannerRequest
        from open_wam.integrations import extract_libero_rollout_observation
        obs = extract_libero_rollout_observation(request['observation'])
        if self.planner is None:
            if len(request.get('history', [])) or len(request.get('executed_actions', [])):
                raise ValueError('First inference after reset must have empty history')
            options = LiberoPolicyEpisodeOptions(benchmark='libero_10', task_id=0, episode_idx=0,
                max_timestep=700, max_chunks=None, execute_action_steps=16, execute_frame_chunk_size=None,
                rollout_frame_chunk_size=None, inference_window_size=None, action_only_rollout=False,
                policy_action_route='native', reset_policy_state_each_chunk=False,
                max_imagined_latent_frames=0, output_dir='.', suffix='', video_fps=20,
                seed=self.seed, save_rollout_video=False, skip_comparison_video=True)
            self.artifacts = LiberoEpisodeArtifacts([obs], coordinates={}, skip_comparison_video=True,
                                                    max_imagined_latent_frames=0)
            self.planner = LiberoPolicyPlanner(self.runtime, options, self.artifacts,
                                               prompt=request['task'], initial_timestep=10, composition=None)
            self.session = self.planner.start([obs])
            observations, actions, reconcile = (obs,), (), False
        else:
            history = [extract_libero_rollout_observation(o) for o in request['history']]
            actions = tuple(np.asarray(a, dtype=np.float32) for a in request['executed_actions'])
            if len(history) != len(actions) or not len(actions):
                raise ValueError('OpenWAM requires every executed control observation')
            for key in obs:
                if not np.array_equal(obs[key], history[-1][key]):
                    raise ValueError('Latest observation disagrees with history')
            for i, (a, o) in enumerate(zip(actions, history)):
                self.artifacts.executed(a, o, timestep=10+self.control_steps+i+1, terminal=False, success=False)
            observations, reconcile = (self.anchor, *history), True
        end = self.control_steps+len(actions)
        result = self.planner.plan(PlannerRequest(session=self.session, observations=observations, actions=actions,
            start=self.control_steps, end=end, reconcile=reconcile, source='gazewam', base_revision=request['sequence']))
        self.session = result.session
        self.control_steps = end
        self.anchor = {k: np.array(v, copy=True) for k, v in obs.items()}
        # The released VTA checkpoint uses raw LIBERO delta controls.
        if any(step.raw_action is None for step in result.steps):
            raise ValueError('Checkpoint needs live pose control conversion')
        return np.stack([step.raw_action for step in result.steps])
