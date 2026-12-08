"""Generate lossless episode HDF5 shards, with only one preview MP4 per task."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import cv2
import h5py
import numpy as np
from compose_focus import phases,selected_box,Writer
from compose_enclosing import enclosing_box
from fetch_full_states import DATASET
from render_cache import render_task
from sim_common import ROOT,make_env


def focus_arrays(meta,z):
    plan,objects=phases(meta,z);n,h,w,_=z['rgb'].shape
    focus=np.empty_like(z['rgb']);alpha=np.empty((n,h,w),np.uint8)
    previous=np.zeros((h,w),np.float32);annotations=[];bad=[]
    for t,step in enumerate(plan):
        labels=[]
        for role,name in step['selected']:
            box,method=selected_box(t,name,meta,z)
            if box is None:bad.append(dict(frame=t,entity=name,reason=method))
            labels.append(dict(role=role,entity=name,box_xyxy=box,box_source=method))
        raw,margin,expanded,box=enclosing_box(labels,w,h,1.2,5)
        x1,y1,x2,y2=box;core=np.zeros((h,w),np.uint8);core[y1:y2,x1:x2]=1
        distance=cv2.distanceTransform(1-core,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        a=np.exp(-.5*(distance/3.)**2);a[distance>9]=0
        a=np.maximum(a,previous*.65);previous=a
        alpha[t]=np.rint(a*255).astype(np.uint8);a=alpha[t].astype(np.float32)/255
        blur=cv2.GaussianBlur(z['rgb'][t],(0,0),sigmaX=7,sigmaY=7)
        focus[t]=np.rint(a[:,:,None]*z['rgb'][t]+(1-a[:,:,None])*blur).astype(np.uint8)
        assert np.array_equal(focus[t,y1:y2,x1:x2],z['rgb'][t,y1:y2,x1:x2])
        annotations.append(dict(frame_index=t,source_state_index=t,phase=step['phase'],selected_entities=labels,
                                interaction_box_xyxy=raw,padding_xy_px=margin,expanded_box_before_clip_xyxy=expanded,
                                focus_box_xyxy=box,core_area_fraction=float(core.mean())))
    return focus,alpha,annotations,objects,bad


def write_episode(root,tid,demo,env):
    source=root/'source'/f'task_{tid:02d}'/f'demo_{demo:03d}'
    out=root/'episodes'/f'task_{tid:02d}';out.mkdir(parents=True,exist_ok=True)
    filename=out/f'demo_{demo:03d}.h5';report_path=out/f'demo_{demo:03d}.json'
    if filename.exists() and report_path.exists():
        report=json.loads(report_path.read_text())
        if report.get('proprio_convention_version')==2:return report
    start=time.perf_counter();meta,z=render_task(tid,source_dir=source,return_data=True,env=env)
    meta['source_demo']=f'demo_{demo}'
    with np.load(source/'trajectory.npz') as data:states=data['states'];actions=data['actions']
    focus,alpha,annotations,plan,missing=focus_arrays(meta,z);n=len(focus)
    assert np.isfinite(z['proprio']).all() and np.isfinite(actions).all()
    assert np.array_equal(focus[alpha==255],z['rgb'][alpha==255])
    assert np.allclose(np.diff(z['timestamps']),.05,atol=1e-6)
    # Pixel-exact regression against the approved v2 pilot for each demo_0.
    pilot_equal=None
    if demo==0:
        with np.load(ROOT/'pilot_v2_enclosing'/f'task_{tid:02d}'/'focus_targets.npz') as p:
            pilot_equal=bool(np.array_equal(focus,p['focus_rgb']) and np.array_equal(alpha,p['alpha_u8']))
        if not pilot_equal:raise AssertionError(f'Approved pilot mismatch task {tid}')
    arrays=dict(rgb=z['rgb'],focus_rgb=focus,focus_alpha=alpha,geom_ids=z['geom_ids'],
                action_sim=actions.astype(np.float32),proprio=z['proprio'],robot_joint_pos=z['robot_joint_pos'],
                sim_state=states,timestamps=z['timestamps'],source_state_index=z['source_state_index'],
                focus_box_xyxy=np.asarray([a['focus_box_xyxy'] for a in annotations],np.int16),
                success=z['success'],goal_values=z['goal_values'],entity_positions=z['positions'].astype(np.float32),
                entity_raw_boxes=z['boxes'],grasp=z['grasp'])
    temporary=filename.with_suffix('.partial')
    with h5py.File(temporary,'w') as f:
        for key,array in arrays.items():
            chunks=(1,*array.shape[1:]) if array.ndim>=3 else True
            f.create_dataset(key,data=array,chunks=chunks,compression='gzip',compression_opts=2,shuffle=True)
        f.create_dataset('annotation_json',data=[json.dumps(a) for a in annotations],dtype=h5py.string_dtype('utf-8'),compression='gzip')
        f.create_dataset('projection',data=z['projection'])
        f.attrs['metadata_json']=json.dumps(meta)
        f.attrs['language']=meta['language'];f.attrs['task_id']=tid;f.attrs['demo_id']=demo
        f.attrs['schema_version']='libero-focus-v2.2';f.attrs['fps']=20
        f.attrs['phase_plan_json']=json.dumps(plan)
        f.attrs['focus_config_json']=json.dumps(dict(scale=1.2,min_margin=5,blur_sigma=7,feather_sigma=3,alpha_decay=.65))
        f.attrs['split']='val' if demo>=45 else 'train'
        f.attrs['proprio_order']='eef_xyz, eef_axis_angle_xyz, gripper_joint_qpos_2 (same pre-action state as RGB)'
        f.attrs['action_convention']='raw LIBERO OSC_POSE delta xyz/axis-angle + gripper command; not normalized or sign-flipped'
    temporary.replace(filename)
    # Verify the actual serialized arrays, not just in-memory composition.
    with h5py.File(filename,'r') as f:
        for key,array in arrays.items():assert np.array_equal(f[key][:],array),key
        assert len(f['annotation_json'])==n
    if demo==0:
        preview=root/'previews';preview.mkdir(exist_ok=True)
        writer=Writer(preview/f'task_{tid:02d}.mp4',256,256,20)
        try:
            for frame in focus:writer.write(frame)
        finally:writer.close()
    h=hashlib.sha256()
    with filename.open('rb') as stream:
        while block:=stream.read(1024*1024):h.update(block)
    report=dict(task_id=tid,demo_id=demo,language=meta['language'],path=str(filename.relative_to(root)),
                split='val' if demo>=45 else 'train',frames=n,fps=20,final_success=bool(z['success'][-1]),
                all_goals_final=bool(z['goal_values'][-1].all()),missing_selected_regions=missing,
                training_eligible=not missing,phase_status='heuristic',
                mean_core_area=float(np.mean([a['core_area_fraction'] for a in annotations])),
                source_states_sha256=json.loads((source/'source.json').read_text())['states_sha256'],
                sha256=h.hexdigest(),bytes=filename.stat().st_size,pilot_pixel_exact_match=pilot_equal,
                proprio_convention_version=2,core_max_pixel_error=0,serialization_roundtrip_passed=True,elapsed_s=time.perf_counter()-start)
    temp=report_path.with_suffix('.partial');temp.write_text(json.dumps(report,indent=2));temp.replace(report_path)
    print(json.dumps(dict(event='episode_ready',task=tid,demo=demo,frames=n,success=report['final_success'],
                          missing_regions=len(missing),seconds=round(report['elapsed_s'],2),MB=round(report['bytes']/1e6,2))),flush=True)
    return report


def task_worker(root,tid,wait_seconds):
    from libero.libero import benchmark
    task=benchmark.get_benchmark_dict()['libero_10']().get_task(tid)
    env=None;reports=[];errors=[]
    try:
        for demo in range(50):
            flag=root/'source'/f'task_{tid:02d}'/f'demo_{demo:03d}'/'source.json';start=time.monotonic()
            while not flag.exists():
                if time.monotonic()-start>wait_seconds:raise TimeoutError(str(flag))
                time.sleep(5)
            if env is None:env=make_env(task)
            try:reports.append(write_episode(root,tid,demo,env))
            except Exception as error:
                errors.append(dict(task=tid,demo=demo,error=repr(error)))
                print('BUILD_ERROR',errors[-1],flush=True)
                env.close();env=None
        return dict(task_id=tid,episodes=reports,errors=errors)
    finally:
        if env is not None:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DATASET);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--tasks',type=int,nargs='+',default=list(range(10)));p.add_argument('--wait-source-seconds',type=int,default=7200)
    args=p.parse_args();start=time.perf_counter();reports=[]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(task_worker,args.root,tid,args.wait_source_seconds) for tid in args.tasks]
        for future in as_completed(futures):reports.append(future.result())
    (args.root/'build_report.json').write_text(json.dumps(dict(tasks=reports,elapsed_s=time.perf_counter()-start),indent=2))
    errors=[e for r in reports for e in r['errors']]
    if errors:raise RuntimeError(errors)
    print('BUILD_COMPLETE',sum(len(r['episodes']) for r in reports),flush=True)


if __name__=='__main__':main()
