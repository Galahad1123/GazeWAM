"""One simulator and one protocol for all policy servers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from transport import Client
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gazewam.paths import LIBERO_ROOT, LIBERO_ASSETS, LIBERO_DATASET, ensure_libero_assets

def mask_observation(raw, wrist_mode='black'):
    # Send only sensor channels needed by policies; never send object poses or goals.
    keys = ('agentview_image', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')
    obs = {k: np.asarray(raw[k]).copy() for k in keys}
    obs['robot0_eye_in_hand_image'] = np.asarray(raw['robot0_eye_in_hand_image']).copy() if wrist_mode == 'full' else np.zeros_like(raw['robot0_eye_in_hand_image'])
    return obs

def validate_actions(actions, count):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < count or not np.isfinite(actions).all():
        raise ValueError('Invalid action chunk')
    return actions[:count]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8100)
    p.add_argument('--model', required=True)
    p.add_argument('--wrist-mode', choices=['black', 'mask', 'full'], default='black')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--libero-root', type=Path, default=LIBERO_ROOT)
    p.add_argument('--tasks', default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--episodes', type=int, default=50)
    p.add_argument('--smoke-chunks', type=int, default=None, help='Short inference validation, excluded from success-rate evaluation')
    args = p.parse_args()
    protocol = json.loads(Path(__file__).with_name('protocol.json').read_text())
    if not 1 <= args.episodes <= 50:
        raise ValueError('episodes must be 1..50')
    args.output.mkdir(parents=True, exist_ok=True)
    import yaml
    ensure_libero_assets(args.libero_root)
    core = args.libero_root / 'libero/libero'
    config = args.output / 'libero_config'
    config.mkdir(exist_ok=True)
    paths = dict(benchmark_root=str(core), bddl_files=str(core/'bddl_files'), init_states=str(core/'init_files'),
                 assets=str(LIBERO_ASSETS if LIBERO_ASSETS.is_dir() else core/'assets'), datasets=str(LIBERO_DATASET))
    (config/'config.yaml').write_text(yaml.safe_dump(paths))
    os.environ['LIBERO_CONFIG_PATH'] = str(config.resolve())
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    sys.path.insert(0, str(args.libero_root))
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    import torch
    import imageio.v2 as imageio
    rpc = Client(args.port)
    metadata = rpc.call('metadata')
    if metadata['model'] != args.model:
        raise ValueError('Server model mismatch')
    if metadata.get('wrist_mode', 'black') != args.wrist_mode:
        raise ValueError('Server wrist intervention mismatch')
    protocol['wrist_intervention'] = 'uint8_rgb_black_before_preprocessing' if args.wrist_mode == 'black' else 'uint8_rgb_black_and_native_wrist_image_mask_false'
    if args.wrist_mode == 'full':
        protocol['wrist_intervention'] = 'none; original two camera RGB observations'
    replan = protocol['replan_steps'][args.model]
    if metadata['replan'] != replan:
        raise ValueError('Server replan length disagrees with protocol')
    if args.smoke_chunks is not None and args.smoke_chunks < 2:
        raise ValueError('Use at least two chunks to verify history feedback')
    manifest = dict(protocol=protocol, server=metadata, tasks=args.tasks, episodes=args.episodes, smoke_chunks=args.smoke_chunks)
    manifest_path = args.output/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Output belongs to another evaluation configuration')
    manifest_path.write_text(json.dumps(manifest, indent=2))
    suite = benchmark.get_benchmark_dict()['libero_10']()
    for task_id in map(int, args.tasks.split(',')):
        task = suite.get_task(task_id)
        init_path = core/'init_files'/task.problem_folder/task.init_states_file
        states = torch.load(init_path, weights_only=False)
        init_hash = hashlib.sha256(init_path.read_bytes()).hexdigest()
        env = OffScreenRenderEnv(bddl_file_name=str(core/'bddl_files'/task.problem_folder/task.bddl_file),
                                camera_heights=256, camera_widths=256, control_freq=20)
        try:
            for episode in range(args.episodes):
                out = args.output/f'task{task_id:02d}_episode{episode:02d}.json'
                if out.exists():
                    continue
                eid = f'{task_id}:{episode}'
                seed = 42 + task_id * 50 + episode
                rpc.call('reset', episode_id=eid, seed=seed)
                env.seed(protocol['environment_seed'])
                env.reset()
                raw = env.set_init_state(states[episode])
                for _ in range(protocol['settle_steps']):
                    raw, _, _, _ = env.step([0,0,0,0,0,0,-1])
                steps, seq, success = 0, 0, False
                history, executed, timings, policy_timings = [], [], [], []
                writer = imageio.get_writer(str(out.with_suffix('.mp4')), fps=20)
                try:
                    while steps < protocol['max_control_steps'] and (args.smoke_chunks is None or seq < args.smoke_chunks):
                        obs = mask_observation(raw, args.wrist_mode)
                        start = time.monotonic()
                        reply = rpc.call('infer', episode_id=eid, sequence=seq, observation=obs,
                                         task=str(task.language), history=history, executed_actions=np.asarray(executed, dtype=np.float32).reshape(-1,7))
                        timings.append(time.monotonic()-start)
                        policy_timings.append(reply['policy_seconds'])
                        actions = validate_actions(reply['actions'], replan)
                        history, executed = [], []
                        for action in actions[:protocol['max_control_steps']-steps]:
                            raw, _, done, _ = env.step(action.tolist())
                            steps += 1
                            history.append(mask_observation(raw, args.wrist_mode))
                            executed.append(action)
                            writer.append_data(np.ascontiguousarray(raw['agentview_image'][::-1,::-1]))
                            success = bool(env.check_success())
                            if success or done:
                                break
                        seq += 1
                        if success or done:
                            break
                finally:
                    writer.close()
                result = dict(task_id=task_id, episode=episode, success=success, steps=steps,
                              seed=seed, init_sha256=init_hash, infer_seconds=timings,
                              policy_seconds=policy_timings, wrist_mode=args.wrist_mode,
                              mode='smoke' if args.smoke_chunks else 'evaluation')
                temporary = out.with_suffix('.tmp')
                temporary.write_text(json.dumps(result, indent=2))
                temporary.replace(out)
                print(json.dumps({k:v for k,v in result.items() if k not in ('infer_seconds', 'policy_seconds')}), flush=True)
        finally:
            env.close()
    results = [json.loads(f.read_text()) for f in args.output.glob('task*_episode*.json')]
    summary = dict(episodes=len(results), successes=sum(r['success'] for r in results))
    if args.smoke_chunks is None:
        summary['success_rate'] = summary['successes']/summary['episodes']
    else:
        summary['mode'] = 'smoke; not a success-rate evaluation'
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
