"""Same-environment timing comparison; replay outputs are NOT used as annotation labels."""
import json
import time
from sim_common import ROOT,make_env,portable_xml
import numpy as np
from libero.libero import benchmark


def main():
    task=benchmark.get_benchmark_dict()['libero_10']().get_task(0)
    src=ROOT/'source_demos'/task.name
    with np.load(src/'trajectory.npz') as z: states=z['states'];actions=z['actions']
    env=make_env(task)
    env.reset_from_xml_string(portable_xml((src/'model.xml').read_text()))
    n=120;results=[]
    try:
        # Warm both rendering modes before timed runs.
        env.sim.set_state_from_flattened(states[0]);env.sim.forward()
        for seg in [False,True]:env.sim.render(camera_name='agentview',width=256,height=256,segmentation=seg)
        for mode in ['restore','replay','replay','restore']:
            env.sim.set_state_from_flattened(states[0]);env.sim.forward()
            begin=time.perf_counter()
            for i in range(n):
                if mode=='restore':
                    env.sim.set_state_from_flattened(states[i]);env.sim.forward();env._post_process()
                else:env.step(actions[i])
                for seg in [False,True]:env.sim.render(camera_name='agentview',width=256,height=256,segmentation=seg)
            elapsed=time.perf_counter()-begin
            results.append(dict(mode=mode,frames=n,elapsed_s=elapsed,fps=n/elapsed))
            print('BENCH',mode,round(elapsed,3),flush=True)
    finally:env.close()
    restore=np.mean([r['elapsed_s'] for r in results if r['mode']=='restore'])
    replay=np.mean([r['elapsed_s'] for r in results if r['mode']=='replay'])
    result=dict(task_id=0,frames_per_run=n,runs=results,restore_speedup_over_action_replay=float(replay/restore),
                scope='Warm single environment, state update plus one RGB and one segmentation render per frame. Excludes startup, geometry extraction and compression. Replay states may diverge and are used only for timing; labels always use official states.')
    (ROOT/'pilot_v1'/'restore_benchmark.json').write_text(json.dumps(result,indent=2))
    print('SPEEDUP',replay/restore,flush=True)


if __name__=='__main__':main()
