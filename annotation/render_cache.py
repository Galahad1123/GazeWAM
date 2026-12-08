"""Restore official states; render paired external RGB / geom IDs without policy or mj_step."""
import argparse
import concurrent.futures
import itertools
import json
import multiprocessing as mp
import time

from sim_common import ROOT, make_env, portable_xml
import numpy as np


def render_task(task_id, size=256, limit=None, output='pilot_v1', source_dir=None,
                destination_dir=None, return_data=False, env=None):
    from libero.libero import benchmark
    from libero.libero.envs.predicates import eval_predicate_fn
    from robosuite.utils.camera_utils import get_camera_transform_matrix
    started = time.perf_counter()
    task = benchmark.get_benchmark_dict()['libero_10']().get_task(task_id)
    src = source_dir if source_dir is not None else ROOT/'source_demos'/task.name
    dest = destination_dir if destination_dir is not None else ROOT/output/f'task_{task_id:02d}'
    if not return_data: dest.mkdir(parents=True, exist_ok=True)
    if not return_data and (dest/'cache.json').exists() and json.loads((dest/'cache.json').read_text()).get('cache_version')==2:
        result=json.loads((dest/'cache.json').read_text())
        result['reused_cache']=True
        return result
    with np.load(src/'trajectory.npz') as archive:
        data={k:archive[k] for k in archive.files}
    states = data['states'][:limit]
    owns_env=env is None
    if owns_env: env = make_env(task, size)
    try:
        env.reset_from_xml_string(portable_xml((src/'model.xml').read_text()))
        env.sim.reset()
        sim = env.sim
        # Camera extrinsics in data are valid only after forward on a restored state.
        sim.set_state_from_flattened(states[0])
        sim.forward()
        # Explicit geom-name lookup after XML restore avoids relying on old numeric IDs.
        entities = {}
        for name, obj in {**env.env.objects_dict, **env.env.fixtures_dict}.items():
            entities[name] = dict(kind='object', geom_ids=[sim.model.geom_name2id(n) for n in obj.visual_geoms+obj.contact_geoms],
                                  body_id=sim.model.body_name2id(obj.root_body))
        gripper = env.env.robots[0].gripper
        entities['gripper'] = dict(kind='gripper', geom_ids=[sim.model.geom_name2id(n) for n in gripper.visual_geoms+gripper.contact_geoms])
        for name, body in [('stove_button','flat_stove_1_button'), ('bottom_drawer','white_cabinet_1_cabinet_bottom'), ('microwave_door','microwave_1_microdoorroot')]:
            if body not in [sim.model.body_id2name(i) for i in range(sim.model.nbody)]: continue
            bid = sim.model.body_name2id(body)
            children = {bid}
            for i in range(bid+1, sim.model.nbody):
                if int(sim.model.body_parentid[i]) in children: children.add(i)
            gids = [i for i in range(sim.model.ngeom) if int(sim.model.geom_bodyid[i]) in children]
            entities[name] = dict(kind='articulated_part', geom_ids=gids, body_id=bid)
        goals = env.env.parsed_problem['goal_state']
        regions = sorted({g[2] for g in goals if len(g) == 3 and g[2] in env.env.object_states_dict and env.env.object_states_dict[g[2]].object_state_type == 'site'})
        for name in regions:
            entities[name] = dict(kind='target_region', site_id=sim.model.site_name2id(name))
        names = list(entities)
        rgb = np.empty((len(states), size, size, 3), np.uint8)
        geom = np.empty((len(states), size, size), np.int16)
        pos = np.zeros((len(states), len(names), 3))
        boxes = np.full((len(states), len(names), 4), -1, np.float32)
        eef = np.zeros((len(states),3))
        grasp = np.zeros((len(states),len(names)),bool)
        goal_values = np.zeros((len(states),len(goals)),bool)
        success = np.zeros(len(states),bool)
        joints = np.empty((len(states),sim.model.nq))
        proprio = np.empty((len(states),8),np.float32)
        robot_joint_pos = np.empty((len(states),7),np.float32)
        from robosuite.utils.transform_utils import convert_quat, quat2axisangle
        projection = get_camera_transform_matrix(sim, 'agentview', size, size)
        corners = np.asarray(list(itertools.product([-1,1],repeat=3)))
        times = {'restore_forward_s':0., 'rgb_s':0., 'segmentation_s':0., 'geometry_s':0.}
        for t,state in enumerate(states):
            start = time.perf_counter()
            sim.set_state_from_flattened(state)
            sim.forward()
            env._post_process()
            times['restore_forward_s'] += time.perf_counter()-start
            start=time.perf_counter()
            rgb[t]=sim.render(camera_name='agentview',width=size,height=size)[::-1]
            times['rgb_s'] += time.perf_counter()-start
            start=time.perf_counter()
            seg=sim.render(camera_name='agentview',width=size,height=size,segmentation=True)[::-1]
            geom[t]=np.where(seg[:,:,0]==5,seg[:,:,1],-1) # mjOBJ_GEOM; exclude sites.
            times['segmentation_s'] += time.perf_counter()-start
            start=time.perf_counter()
            eef[t]=sim.data.site_xpos[env.env.robots[0].eef_site_id]
            joints[t]=sim.data.qpos
            robot=env.env.robots[0]
            orientation=quat2axisangle(convert_quat(sim.data.get_body_xquat(robot.robot_model.eef_name),to='xyzw'))
            proprio[t]=np.r_[eef[t],orientation,sim.data.qpos[robot._ref_gripper_joint_pos_indexes]]
            robot_joint_pos[t]=sim.data.qpos[robot._ref_joint_pos_indexes]
            for j,name in enumerate(names):
                ent=entities[name]
                if ent['kind']=='target_region':
                    sid=ent['site_id']
                    center=sim.data.site_xpos[sid]
                    pos[t,j]=center
                    verts=(corners*sim.model.site_size[sid])@sim.data.site_xmat[sid].reshape(3,3).T+center
                    pts=np.c_[verts,np.ones(8)]@projection.T
                    if np.all(pts[:,2]>0):
                        uv=pts[:,:2]/pts[:,2:3]
                        boxes[t,j]=[uv[:,0].min(),uv[:,1].min(),uv[:,0].max()+1,uv[:,1].max()+1]
                else:
                    pos[t,j]=eef[t] if name=='gripper' else sim.data.body_xpos[ent['body_id']]
                    yy,xx=np.where(np.isin(geom[t],ent['geom_ids']))
                    if len(xx): boxes[t,j]=[xx.min(),yy.min(),xx.max()+1,yy.max()+1]
                    if name in env.env.objects_dict:
                        grasp[t,j]=env.env._check_grasp(gripper,env.env.objects_dict[name])
            for j,g in enumerate(goals):
                goal_values[t,j]=eval_predicate_fn(g[0],*[env.env.object_states_dict[n] for n in g[1:]])
            success[t]=env.check_success()
            times['geometry_s'] += time.perf_counter()-start
            if t % 100 == 0: print('RENDER',task_id,t,len(states),flush=True)
        # Check original HDF5 observations against restored eef at offset 0 and +1.
        # Official create_dataset stores pre-action states but post-action observations.
        ref=data.get('ee_pos',data.get('reference_post_action_ee_pos',eef))[:len(states)]
        alignment=dict(eef_same_index_mean_error_m=float(np.linalg.norm(eef-ref,axis=1).mean()),
                       eef_next_state_mean_error_m=float(np.linalg.norm(eef[1:]-ref[:-1],axis=1).mean()))
        arrays=dict(rgb=rgb,geom_ids=geom,positions=pos,boxes=boxes,eef=eef,
                    grasp=grasp,goal_values=goal_values,success=success,qpos=joints,proprio=proprio,
                    robot_joint_pos=robot_joint_pos,timestamps=states[:,0],source_state_index=np.arange(len(states)),projection=projection)
        if not return_data: np.savez_compressed(dest/'cache.npz',**arrays)
        meta=dict(cache_version=2,task_id=task_id,task_name=task.name,language=task.language,source_demo='demo_0',
                  source=str(src),resolution=[size,size],num_frames=len(states),
                  fps=float(1/np.median(np.diff(states[:,0]))),entities=entities,entity_order=names,
                  goals=goals,object_of_interest=env.obj_of_interest,
                  orientation='top-left origin; raw MuJoCo RGB and geom IDs both vertically flipped',
                  rgb_origin='re-rendered from exact official states; NOT old RGB paired by index',
                  original_observation_alignment=alignment,final_state_success=bool(success[-1]),
                  timing=times,elapsed_s=time.perf_counter()-started)
        if not return_data: (dest/'cache.json').write_text(json.dumps(meta,indent=2))
        print('DONE_RENDER',task_id,'frames',len(states),'success',bool(success[-1]),'seconds',round(meta['elapsed_s'],2),flush=True)
        return (meta,arrays) if return_data else meta
    finally:
        if owns_env: env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',type=int,default=list(range(10)))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--limit',type=int)
    p.add_argument('--output',default='pilot_v1')
    args=p.parse_args()
    start=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(render_task,t,256,args.limit,args.output) for t in args.tasks]
        results=[f.result() for f in futures]
    report=dict(workers=args.workers,wall_s=time.perf_counter()-start,
                frames=sum(x['num_frames'] for x in results if not x.get('reused_cache')),
                reused_frames=sum(x['num_frames'] for x in results if x.get('reused_cache')),tasks=args.tasks)
    report['frames_per_second']=report['frames']/report['wall_s']
    (ROOT/args.output/'render_run.json').write_text(json.dumps(report,indent=2))
    print('RENDER_SUMMARY',report,flush=True)


if __name__=='__main__': main()
