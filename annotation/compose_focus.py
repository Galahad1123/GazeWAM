"""Compose reviewable, phase-aware focus targets entirely from cached RGB/geometry."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paths import ANNOTATION_ROOT as ROOT
COLORS={'gripper':(70,230,120),'object':(255,185,40),'target':(40,190,255),'interaction_part':(230,105,255)}
cv2.setNumThreads(1)


def terminal_true_start(a):
    """First frame of terminal true run; never fabricate completion for failed demos."""
    if not a[-1]: return len(a)-1
    false=np.flatnonzero(~a)
    return int(false[-1]+1) if len(false) else 0


def phases(meta,z):
    names=meta['entity_order']; n=len(z['rgb']); plans=[]
    for gi,g in enumerate(meta['goals']):
        if len(g)!=3: continue
        obj,target=g[1:]; j=names.index(obj)
        movement=np.linalg.norm(z['positions'][:,j]-z['positions'][0,j],axis=1)
        moving=np.flatnonzero(movement>0.015)
        held=np.flatnonzero(z['grasp'][:,j])
        pickup=min(int(moving[0]) if len(moving) else n-1,int(held[0]) if len(held) else n-1)
        achieved=terminal_true_start(z['goal_values'][:,gi])
        release=max(achieved+6,int(held[-1])+4 if len(held) else achieved+6)
        distances=np.linalg.norm(z['positions'][:,j]-z['positions'][:,names.index(target)],axis=1)
        near=np.flatnonzero((distances<0.11)&(np.arange(n)>=pickup+3))
        place_start=max(pickup,min(achieved-10,int(near[0]) if len(near) else achieved-10))
        plans.append(dict(object=obj,target=target,pickup=pickup,place_start=place_start,achieved=achieved,end=min(n-1,release),goal_index=gi))
    plans.sort(key=lambda x:x['pickup'])
    # Placement completion must not overlap the next object's acquisition.
    for a,b in zip(plans,plans[1:]): a['end']=min(a['end'],max(a['achieved'],b['pickup']-8))
    turn=[i for i,g in enumerate(meta['goals']) if g[0]=='turnon']
    turn_end=terminal_true_start(z['goal_values'][:,turn[0]])+4 if turn else 0
    close=[g for g in meta['goals'] if g[0]=='close']
    result=[]
    for t in range(n):
        selected=[('gripper','gripper')]
        if t<turn_end:
            phase='turn_on'; selected.append(('interaction_part','stove_button'))
        else:
            pending=[p for p in plans if t<=p['end']]
            if pending:
                p=pending[0]; selected.append(('object',p['object']))
                if t<p['pickup']:
                    phase='approach_grasp'
                else:
                    selected.append(('target',p['target']))
                    phase='place_release' if t>=p['place_start'] else 'transport'
            elif close:
                phase='close'; part='bottom_drawer' if 'bottom_drawer' in names else 'microwave_door'
                selected.append(('interaction_part',part))
            else:
                phase='finish'
                # Keep the final interaction visible during the short terminal hold.
                p=plans[-1]; selected += [('object',p['object']),('target',p['target'])]
        result.append(dict(phase=phase,selected=selected))
    return result,plans


def safe_box(b,w,h,pad=0):
    return [max(0,int(np.floor(b[0]-pad))),max(0,int(np.floor(b[1]-pad))),
            min(w,int(np.ceil(b[2]+pad))),min(h,int(np.ceil(b[3]+pad)))]


def selected_box(t,name,meta,z):
    j=meta['entity_order'].index(name); b=z['boxes'][t,j]; size=meta['resolution'][0]
    if meta['entities'][name]['kind']!='target_region':
        mask=np.isin(z['geom_ids'][t],meta['entities'][name]['geom_ids']).astype(np.uint8)
        count,components,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
        if count>1:
            # OpenGL ID colours can leave 1-2 px disconnected speckles at edges.
            # Keep all substantial components, including disconnected fingers/handles.
            minimum=max(4,int(np.ceil(stats[1:,cv2.CC_STAT_AREA].max()*.01)))
            ids=np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=minimum)+1
            if len(ids):
                s=stats[ids]
                return [float(s[:,0].min()),float(s[:,1].min()),float((s[:,0]+s[:,2]).max()),float((s[:,1]+s[:,3]).max())],'visible_segmentation_cleaned'
        b=np.full(4,-1)
    if b[2]>b[0] and b[3]>b[1]:
        return b.tolist(), 'projected_region'
    # Occluded objects remain semantically active. Mark this as an amodal *point*
    # neighbourhood, never as an observed segmentation or fabricated full-object box.
    pt=z['projection']@np.r_[z['positions'][t,j],1.]
    if pt[2]<=0: return None,'behind_camera'
    u,v=pt[:2]/pt[2]
    if not (0<=u<size and 0<=v<size): return None,'outside_image'
    return [float(u-8),float(v-8),float(u+8),float(v+8)],'occluded_projected_point'


class Writer:
    def __init__(self,path,w,h,fps):
        self.proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-threads','1','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    def write(self,a): self.proc.stdin.write(np.ascontiguousarray(a).tobytes())
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait()!=0: raise RuntimeError('ffmpeg encoding failed')


def compose(dest,sigma=7.,padding=5,feather=3.):
    start=time.perf_counter();meta=json.loads((dest/'cache.json').read_text())
    with np.load(dest/'cache.npz') as archive:
        z={k:archive[k] for k in archive.files}
    plan,objects=phases(meta,z);n,h,w,_=z['rgb'].shape
    focus=np.empty_like(z['rgb']);alpha=np.empty((n,h,w),np.uint8)
    ann=[];old_alpha=np.zeros((h,w),np.float32);core_errors=[];cover=[];fallback=Counter()
    writers=[Writer(dest/name,w,h,meta['fps']) for name in ['original.mp4','focus.mp4']]
    review=Writer(dest/'comparison.mp4',w*3,h+32,meta['fps'])
    snapshots={};sampleids=set(np.linspace(0,n-1,5).astype(int).tolist())
    sampleids.update(p['pickup'] for p in objects)
    try:
        for t,step in enumerate(plan):
            rgb=z['rgb'][t];core=np.zeros((h,w),np.uint8);overlay=rgb.copy();labels=[]
            for role,name in step['selected']:
                b,method=selected_box(t,name,meta,z);fallback[method]+=1
                info=dict(role=role,entity=name,box_xyxy=b,box_source=method)
                if b is not None:
                    box=safe_box(b,w,h,padding);x1,y1,x2,y2=box
                    if x2>x1 and y2>y1: core[y1:y2,x1:x2]=1
                    info['focus_box_xyxy']=box
                    cv2.rectangle(overlay,(x1,y1),(max(x1,x2-1),max(y1,y2-1)),COLORS[role],1)
                    cv2.putText(overlay,role,(x1,max(9,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.29,COLORS[role],1,cv2.LINE_AA)
                labels.append(info)
            distance=cv2.distanceTransform(1-core,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            a=np.exp(-.5*(distance/feather)**2);a[distance>feather*3]=0
            # Preserve current core exactly; decay old support to soften phase switches.
            a=np.maximum(a,old_alpha*.65);old_alpha=a
            alpha[t]=np.rint(a*255).astype(np.uint8)
            a=alpha[t].astype(np.float32)/255
            blur=cv2.GaussianBlur(rgb,(0,0),sigmaX=sigma,sigmaY=sigma)
            focus[t]=np.rint(a[:,:,None]*rgb+(1-a[:,:,None])*blur).astype(np.uint8)
            core_errors.append(int(np.abs(focus[t][core>0].astype(int)-rgb[core>0].astype(int)).max(initial=0)))
            cover.append(float(core.mean()))
            panel=np.zeros((h+32,w*3,3),np.uint8)
            panel[32:,:w]=rgb;panel[32:,w:2*w]=overlay;panel[32:,2*w:]=focus[t]
            for j,title in enumerate(['Original','Role boxes', 'Focus target']):
                cv2.putText(panel,title,(j*w+6,13),cv2.FONT_HERSHEY_SIMPLEX,.38,(230,230,230),1,cv2.LINE_AA)
            cv2.putText(panel,f'Task {meta["task_id"]:02d} | {t:03d}/{n-1} | {step["phase"]}',(6,27),cv2.FONT_HERSHEY_SIMPLEX,.32,(220,220,220),1,cv2.LINE_AA)
            writers[0].write(rgb);writers[1].write(focus[t]);review.write(panel)
            if t in sampleids: snapshots[t]=panel.copy()
            ann.append(dict(frame_index=t,source_state_index=int(z['source_state_index'][t]),
                            simulation_time_s=float(z['timestamps'][t]),video_time_s=t/meta['fps'],
                            phase=step['phase'],selected_entities=labels,core_area_fraction=cover[-1],
                            success=bool(z['success'][t]),review_status='heuristic_pilot'))
    finally:
        for writer in writers+[review]: writer.close()
    np.savez_compressed(dest/'focus_targets.npz',focus_rgb=focus,alpha_u8=alpha,source_state_index=z['source_state_index'],timestamps=z['timestamps'])
    (dest/'annotations.jsonl').write_text('\n'.join(json.dumps(a) for a in ann)+'\n')
    # Pick five evenly spaced frames for a compact per-task sheet.
    ids=np.linspace(0,n-1,5).astype(int)
    Image.fromarray(np.concatenate([snapshots[int(t)] for t in ids],axis=0)).save(dest/'contact_sheet.jpg',quality=94)
    intervals=[]
    for t,a in enumerate(ann):
        signature=(a['phase'],tuple((x['role'],x['entity']) for x in a['selected_entities']))
        if t==0 or signature!=previous:
            intervals.append(dict(start_frame=t,end_frame=t,phase=a['phase'],entities=[x['entity'] for x in a['selected_entities']]))
        else: intervals[-1]['end_frame']=t
        previous=signature
    summary=dict(task_id=meta['task_id'],language=meta['language'],frames=n,duration_s=n/meta['fps'],
                 resolution=[w,h],fps=meta['fps'],final_state_success=meta['final_state_success'],
                 phase_intervals=intervals,object_plan=objects,phase_counts=dict(Counter(a['phase'] for a in ann)),
                 box_sources=dict(fallback),core_area_mean=float(np.mean(cover)),core_area_max=max(cover),
                 preserved_core_max_error=max(core_errors),sigma=sigma,padding=padding,feather=feather,
                 segmentation_cleanup='Keep connected components with >= max(4, ceil(1% largest component)) pixels; raw geom IDs remain cached',
                 annotation_status='automatic heuristic pilot; representative frames inspected; not exhaustively human-verified',
                 composition_elapsed_s=time.perf_counter()-start)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print('COMPOSED',meta['task_id'],n,'frames','core',round(summary['core_area_mean'],3),'s',round(summary['composition_elapsed_s'],2),flush=True)
    return summary


def gallery(root,summaries):
    cards=[]
    for m in summaries:
        folder=f'task_{m["task_id"]:02d}'
        cards.append(f'''<article><h2>任务 {m['task_id']:02d}</h2><p>{html.escape(m['language'])}</p>
        <video controls preload="metadata" poster="{folder}/contact_sheet.jpg" src="{folder}/comparison.mp4"></video>
        <p>{m['frames']} 帧 · {m['duration_s']:.2f} 秒 · 清晰核心平均占比 {m['core_area_mean']:.1%}</p>
        <p><a href="{folder}/original.mp4">原始视频</a> · <a href="{folder}/focus.mp4">Focus 视频</a> · <a href="{folder}/contact_sheet.jpg">分阶段预览</a> · <a href="{folder}/annotations.jsonl">逐帧标注</a></p></article>''')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>LIBERO-10 Focus 标注首批预览</title>
    <style>body{font:16px/1.6 system-ui;background:#15191f;color:#e7edf5;max-width:1100px;margin:32px auto;padding:0 20px}h1{font-size:28px}article{background:#222a34;padding:20px;border-radius:12px;margin:24px 0}video{width:100%;max-width:960px;background:#000}a{color:#75c5ff}small{color:#bdc9d7}.legend{padding:14px;background:#222a34}</style>
    <h1>LIBERO-10：仿真辅助 Focus 标注首批预览</h1>
    <p>10 个任务各一条官方 demo_0；256×256，20 FPS。对比视频从左到右：重渲染 RGB、角色标注、Focus 目标。</p>
    <p class="legend"><span style="color:#46e678">绿色：夹爪</span> · <span style="color:#ffb928">黄色：当前操作物</span> · <span style="color:#28beff">蓝色：目标区域</span> · <span style="color:#e669ff">紫色：关节交互部件</span></p>
    <p>RGB 与分割来自同一仿真状态。背景高斯模糊 σ=7 px，关键区域外扩 5 px，边缘羽化 3 px；核心像素保持原值。Focus 视频无框、无文字。阶段使用几何、接触及任务谓词自动推断，属于待复核的小批样例。</p>
    <p>缓存与 focus_targets.npz 保留无损训练帧；MP4 仅供预览。遮挡时的投影邻域和目标区域是仿真辅助标签，不代表可见物体分割。未将腕部视图作为标注输入。</p>'''+''.join(cards)+'</html>'
    page=page.replace('10 个任务各一条官方 demo_0',f'{len(summaries)} 个任务各一条官方 demo_0')
    page=page.replace('σ=7 px',f'σ={summaries[0]["sigma"]:g} px').replace('外扩 5 px',f'外扩 {summaries[0]["padding"]} px').replace('羽化 3 px',f'羽化 {summaries[0]["feather"]:g} px')
    (root/'index.html').write_text(page)
    (root/'summary.json').write_text(json.dumps(dict(tasks=summaries,total_frames=sum(s['frames'] for s in summaries)),indent=2))
    # Ten rows, original/annotation/focus at one representative transport/interaction frame.
    sheets=[]
    for m in summaries:
        d=root/f'task_{m["task_id"]:02d}'
        im=Image.open(d/'contact_sheet.jpg')
        # Second sampled frame for early interaction, third for transfer, fixed per-task choice.
        row=im.crop((0,2*288,768,3*288))
        sheets.append(np.asarray(row))
    Image.fromarray(np.concatenate(sheets,axis=0)).save(root/'overview.jpg',quality=94)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='pilot_v1');p.add_argument('--tasks',nargs='+',type=int,default=list(range(10)))
    p.add_argument('--sigma',type=float,default=7.)
    p.add_argument('--padding',type=int,default=5)
    p.add_argument('--feather',type=float,default=3.)
    args=p.parse_args();root=ROOT/args.root
    if args.sigma<=0 or args.feather<=0 or args.padding<0: p.error('sigma/feather must be positive; padding nonnegative')
    summaries=[compose(root/f'task_{i:02d}',args.sigma,args.padding,args.feather) for i in args.tasks]
    gallery(root,summaries)


if __name__=='__main__':main()
