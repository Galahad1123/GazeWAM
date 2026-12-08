"""Build an expanded enclosing-box variant from the existing v1 annotations only."""
import argparse
import copy
import hashlib
import html
import json
import math
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

from compose_focus import COLORS, ROOT, Writer


def enclosing_box(labels, width, height, scale, minimum):
    boxes=np.asarray([x['box_xyxy'] for x in labels if x['box_xyxy'] is not None],dtype=float)
    if not len(boxes): raise ValueError('No valid component boxes')
    raw=np.r_[boxes[:,:2].min(axis=0),boxes[:,2:].max(axis=0)]
    margin=np.maximum((raw[2:]-raw[:2])*(scale-1)/2,minimum)
    expanded=raw+np.r_[-margin,margin]
    clipped=[max(0,math.floor(expanded[0])),max(0,math.floor(expanded[1])),
             min(width,math.ceil(expanded[2])),min(height,math.ceil(expanded[3]))]
    if not (clipped[0]<clipped[2] and clipped[1]<clipped[3]): raise ValueError(clipped)
    return raw.tolist(),margin.tolist(),expanded.tolist(),clipped


def compose_task(source,dest,scale,minimum):
    started=time.perf_counter();dest.mkdir(parents=True,exist_ok=True)
    meta=json.loads((source/'cache.json').read_text())
    old_summary=json.loads((source/'summary.json').read_text())
    old_annotations=[json.loads(s) for s in (source/'annotations.jsonl').read_text().splitlines()]
    with np.load(source/'cache.npz') as z:
        rgb=z['rgb'];indices=z['source_state_index'];timestamps=z['timestamps']
    with np.load(source/'focus_targets.npz') as z:
        old_focus=z['focus_rgb'];old_alpha=z['alpha_u8']
    n,h,w,_=rgb.shape
    assert len(old_annotations)==len(old_focus)==n
    sigma=old_summary['sigma'];feather=old_summary['feather']
    focus=np.empty_like(rgb);alpha=np.empty((n,h,w),np.uint8)
    previous_alpha=np.zeros((h,w),np.float32);annotations=[]
    focus_writer=Writer(dest/'focus.mp4',w,h,meta['fps'])
    comparison_writer=Writer(dest/'comparison.mp4',4*w,h+32,meta['fps'])
    picks=set(np.linspace(0,n-1,5).astype(int));snapshots={};core_areas=[]
    try:
        for t,old in enumerate(old_annotations):
            raw,margin,expanded,box=enclosing_box(old['selected_entities'],w,h,scale,minimum)
            x1,y1,x2,y2=box
            core=np.zeros((h,w),np.uint8);core[y1:y2,x1:x2]=1
            distance=cv2.distanceTransform(1-core,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            a=np.exp(-.5*(distance/feather)**2);a[distance>feather*3]=0
            a=np.maximum(a,previous_alpha*.65);previous_alpha=a
            alpha[t]=np.rint(a*255).astype(np.uint8);a=alpha[t].astype(np.float32)/255
            blur=cv2.GaussianBlur(rgb[t],(0,0),sigmaX=sigma,sigmaY=sigma)
            focus[t]=np.rint(a[:,:,None]*rgb[t]+(1-a[:,:,None])*blur).astype(np.uint8)
            # Current expanded core must preserve source pixels and enclose every v1 core.
            assert np.array_equal(focus[t,y1:y2,x1:x2],rgb[t,y1:y2,x1:x2])
            assert np.all(alpha[t]>=old_alpha[t]),'Expanded variant unexpectedly loses v1 support'
            overlay=rgb[t].copy()
            for label in old['selected_entities']:
                if label['box_xyxy'] is None: continue
                b=label['box_xyxy']
                cv2.rectangle(overlay,(int(b[0]),int(b[1])),(int(b[2])-1,int(b[3])-1),COLORS[label['role']],1)
            cv2.rectangle(overlay,(x1,y1),(x2-1,y2-1),(255,255,255),2)
            panel=np.zeros((h+32,w*4,3),np.uint8)
            for j,(frame,title) in enumerate(zip([rgb[t],old_focus[t],focus[t],overlay],
                                                ['Original','Small boxes v1','Enclosing box v2','Components + final box'])):
                panel[32:,j*w:(j+1)*w]=frame
                cv2.putText(panel,title,(j*w+5,13),cv2.FONT_HERSHEY_SIMPLEX,.37,(235,235,235),1,cv2.LINE_AA)
            cv2.putText(panel,f'Task {meta["task_id"]:02d} | {t:03d}/{n-1} | {old["phase"]}',(5,27),cv2.FONT_HERSHEY_SIMPLEX,.33,(220,220,220),1,cv2.LINE_AA)
            area=float(core.mean());core_areas.append(area)
            cv2.putText(panel,f'Clear core: {area:.1%}',(2*w+5,27),cv2.FONT_HERSHEY_SIMPLEX,.33,(220,220,220),1,cv2.LINE_AA)
            focus_writer.write(focus[t]);comparison_writer.write(panel)
            if t in picks:snapshots[t]=panel.copy()
            entry=copy.deepcopy(old)
            for label in entry['selected_entities']:
                if 'focus_box_xyxy' in label:
                    label['v1_padded_component_box_xyxy']=label.pop('focus_box_xyxy')
            entry.update(interaction_box_xyxy=raw,padding_xy_px=margin,expanded_box_before_clip_xyxy=expanded,
                         focus_box_xyxy=box,core_area_fraction=area,v1_core_area_fraction=old['core_area_fraction'])
            annotations.append(entry)
    finally:
        focus_writer.close();comparison_writer.close()
    np.savez_compressed(dest/'focus_targets.npz',focus_rgb=focus,alpha_u8=alpha,source_state_index=indices,timestamps=timestamps)
    (dest/'annotations.jsonl').write_text('\n'.join(json.dumps(x) for x in annotations)+'\n')
    Image.fromarray(np.concatenate([snapshots[t] for t in sorted(picks)],axis=0)).save(dest/'contact_sheet.jpg',quality=94)
    middle=sorted(picks)[2]
    Image.fromarray(snapshots[middle]).save(dest/'preview.jpg',quality=94)
    summary=dict(task_id=meta['task_id'],language=meta['language'],frames=n,fps=meta['fps'],resolution=[w,h],
                 duration_s=n/meta['fps'],source_directory=str(source.relative_to(ROOT)),
                 source_annotations_sha256=hashlib.sha256((source/'annotations.jsonl').read_bytes()).hexdigest(),
                 method='minimum enclosing rectangle of raw component boxes; expand centered; then clip to image',
                 scale=scale,min_margin_per_side_px=minimum,sigma=sigma,feather=feather,previous_alpha_decay=.65,
                 core_area_mean=float(np.mean(core_areas)),core_area_max=max(core_areas),v1_core_area_mean=old_summary['core_area_mean'],
                 core_max_pixel_error=0,all_v1_alpha_preserved_or_increased=True,
                 phases_and_entity_selection='unchanged from v1; heuristic pilot annotations',elapsed_s=time.perf_counter()-started)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print('COMPOSED',meta['task_id'],n,'frames',f'{old_summary["core_area_mean"]:.1%} -> {summary["core_area_mean"]:.1%}',flush=True)
    return summary


def validate_task(source,dest,summary):
    old=[json.loads(s) for s in (source/'annotations.jsonl').read_text().splitlines()]
    new=[json.loads(s) for s in (dest/'annotations.jsonl').read_text().splitlines()]
    with np.load(source/'cache.npz') as z:rgb=z['rgb'];indices=z['source_state_index'];times=z['timestamps']
    with np.load(dest/'focus_targets.npz') as z:
        focus=z['focus_rgb'];alpha=z['alpha_u8']
        assert np.array_equal(indices,z['source_state_index']) and np.array_equal(times,z['timestamps'])
    assert len(old)==len(new)==len(rgb)==len(focus)==summary['frames']
    assert np.array_equal(focus[alpha==255],rgb[alpha==255])
    h,w=rgb.shape[1:3]
    for t,(a,b) in enumerate(zip(old,new)):
        assert a['phase']==b['phase'] and a['source_state_index']==b['source_state_index']==t
        for la,lb in zip(a['selected_entities'],b['selected_entities']):
            for key in ['role','entity','box_xyxy','box_source']:assert la[key]==lb[key]
        assert len(a['selected_entities'])==len(b['selected_entities'])
        # Independently check centered 1.2x width/height, minimum margin and image clipping.
        boxes=[l['box_xyxy'] for l in a['selected_entities'] if l['box_xyxy'] is not None]
        xmin=min(x[0] for x in boxes);ymin=min(x[1] for x in boxes)
        xmax=max(x[2] for x in boxes);ymax=max(x[3] for x in boxes)
        mx=max((xmax-xmin)*(summary['scale']-1)/2,summary['min_margin_per_side_px'])
        my=max((ymax-ymin)*(summary['scale']-1)/2,summary['min_margin_per_side_px'])
        expected=[max(0,math.floor(xmin-mx)),max(0,math.floor(ymin-my)),min(w,math.ceil(xmax+mx)),min(h,math.ceil(ymax+my))]
        assert expected==b['focus_box_xyxy']
        x1,y1,x2,y2=expected
        assert (alpha[t,y1:y2,x1:x2]==255).all()
        assert np.array_equal(focus[t,y1:y2,x1:x2],rgb[t,y1:y2,x1:x2])
        assert b['core_area_fraction']>=a['core_area_fraction']
    videos={}
    for name,width,height in [('focus.mp4',w,h),('comparison.mp4',4*w,h+32)]:
        res=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries',
                            'stream=width,height,nb_read_frames,r_frame_rate','-of','json',str(dest/name)],capture_output=True,text=True,check=True)
        v=json.loads(res.stdout)['streams'][0]
        assert int(v['nb_read_frames'])==len(rgb) and v['width']==width and v['height']==height
        videos[name]=v
    return dict(task_id=summary['task_id'],frames=len(rgb),passed=True,core_max_pixel_error=0,videos=videos)


def gallery(output,summaries):
    mean=lambda key:sum(s[key]*s['frames'] for s in summaries)/sum(s['frames'] for s in summaries)
    cards=[]
    for s in summaries:
        d=f'task_{s["task_id"]:02d}'
        cards.append(f'''<article><h2>任务 {s['task_id']:02d}</h2><p>{html.escape(s['language'])}</p>
        <video controls preload="metadata" poster="{d}/preview.jpg" src="{d}/comparison.mp4"></video>
        <p>{s['frames']} 帧 · {s['duration_s']:.2f} 秒 · 清晰核心平均占比：{s['v1_core_area_mean']:.1%} → {s['core_area_mean']:.1%}</p>
        <p><a href="{d}/focus.mp4">大框版 Focus 视频</a> · <a href="{d}/contact_sheet.jpg">五个时刻的对照</a> · <a href="{d}/annotations.jsonl">逐帧标注</a></p></article>''')
    s=summaries[0]
    body=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Focus v2：扩大外接框对比</title>
    <style>body{{font:16px/1.65 system-ui;background:#15191f;color:#e7edf5;max-width:1200px;margin:32px auto;padding:0 20px}}article{{background:#222a34;padding:20px;border-radius:12px;margin:24px 0}}video{{width:100%;background:#000}}a{{color:#75c5ff}}</style>
    <h1>Focus v2：扩大外接框对比</h1>
    <p>从左到右：原始 RGB ／ 小框版 v1 ／ 大框版 v2 ／ 小框及最终大框。白框是最终清晰区域，彩色框是原始组件标注。</p>
    <p>先求组件框的最小外接矩形，再保持中心不变，将总宽、高各扩大到 {s['scale']:g} 倍，每侧至少留 {s['min_margin_per_side_px']:g} 像素，最后裁到图像边界。宽高分别计算，未强制变成正方形。</p>
    <p>背景模糊 σ={s['sigma']:g} px，向外羽化尺度 {s['feather']:g} px；阶段及实体选择与 v1 一致，全部复用缓存。平均清晰核心占比 {mean('v1_core_area_mean'):.1%} → {mean('core_area_mean'):.1%}。</p>
    <p>10 条轨迹共 2,919 帧，256×256、20 FPS。Focus 视频无框无文字；无损数据在各任务 focus_targets.npz。角色及阶段仍是首批启发式标注。</p>
    <p><a href="../pilot_v1/index.html">查看原版</a> · <a href="overview.jpg">十任务总览</a> · <a href="validation.json">检查结果</a></p>'''
    (output/'index.html').write_text(body+''.join(cards)+'</html>')
    rows=[np.asarray(Image.open(output/f'task_{s["task_id"]:02d}'/'preview.jpg')) for s in summaries]
    Image.fromarray(np.concatenate(rows,axis=0)).save(output/'overview.jpg',quality=94)
    report=dict(tasks=summaries,total_frames=sum(s['frames'] for s in summaries),
                v1_core_area_mean=mean('v1_core_area_mean'),v2_core_area_mean=mean('core_area_mean'),
                composition_total_s=sum(s['elapsed_s'] for s in summaries))
    (output/'summary.json').write_text(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='pilot_v1');p.add_argument('--output',default='pilot_v2_enclosing')
    p.add_argument('--scale',type=float,default=1.2);p.add_argument('--min-margin',type=float,default=5.)
    p.add_argument('--tasks',nargs='+',type=int,default=list(range(10)))
    p.add_argument('--validate-only',action='store_true',help='Validate existing outputs and rebuild the gallery without recomposing videos')
    args=p.parse_args();source=ROOT/args.source;output=ROOT/args.output
    if source.resolve()==output.resolve():p.error('Output must differ from source')
    if args.scale<1 or args.min_margin<5:p.error('Require scale >= 1 and minimum margin >= 5 to retain v1 support')
    output.mkdir(parents=True,exist_ok=True)
    summaries=[];checks=[]
    for tid in args.tasks:
        src=source/f'task_{tid:02d}';dest=output/f'task_{tid:02d}'
        if args.validate_only:
            summary=json.loads((dest/'summary.json').read_text())
            assert summary['scale']==args.scale and summary['min_margin_per_side_px']==args.min_margin
            assert summary['source_annotations_sha256']==hashlib.sha256((src/'annotations.jsonl').read_bytes()).hexdigest()
        else:
            summary=compose_task(src,dest,args.scale,args.min_margin)
        checks.append(validate_task(src,dest,summary));summaries.append(summary)
    gallery(output,summaries)
    (output/'validation.json').write_text(json.dumps(dict(passed=True,total_frames=sum(x['frames'] for x in checks),tasks=checks),indent=2))
    print('ALL_VALIDATED',sum(x['frames'] for x in checks),'frames',flush=True)


if __name__=='__main__':main()
