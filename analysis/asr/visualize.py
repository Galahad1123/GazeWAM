"""RGB heat-map overlays and descriptive statistics for original-model A/B."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import ranks,topmask
p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.repo.resolve()/'src'))
from vpp2.utils.video_io import save_mp4
def palette(x):
 # Fixed blue/cyan/yellow/red scale; no optional plotting dependency.
 anchors=np.array([[.1,.2,.8],[0,.8,1],[1,.9,0],[1,.1,0]])
 return np.stack([np.interp(x,np.linspace(0,1,4),anchors[:,c]) for c in range(3)],-1)
def rgbpair(views):return Image.fromarray(np.concatenate([np.array(Image.fromarray(v).resize((224,224),Image.Resampling.BILINEAR)) for v in views],1))
def overlay(base,score,chosen=None):
 # Resize each view independently, never interpolate over the camera seam.
 heat=np.concatenate([np.array(Image.fromarray(score[:,off:off+14].astype('float32'),mode='F').resize((224,224),Image.Resampling.NEAREST)) for off in (0,14)],1)
 alpha=(.55*heat)[...,None];colors=palette(heat)[...,:3]*255
 result=Image.fromarray(np.uint8(np.clip(np.array(base)*(1-alpha)+colors*alpha,0,255)))
 if chosen is not None:
  d=ImageDraw.Draw(result)
  for y,x in zip(*np.where(chosen)):
   # Outer edges only, keeping the underlying RGB readable.
   for dy,dx,xy in [(-1,0,(x*16,y*16,x*16+15,y*16)),(1,0,(x*16,y*16+15,x*16+15,y*16+15)),(0,-1,(x*16,y*16,x*16,y*16+15)),(0,1,(x*16+15,y*16,x*16+15,y*16+15))]:
    yy,xx=y+dy,x+dx
    if yy<0 or yy>=14 or xx<0 or xx>=28 or xx//14!=x//14 or not chosen[yy,xx]:d.line(xy,fill='white',width=1)
 return result
reports=[];links=[]
for tid in range(10):
 data=np.load(a.inputs/f'task{tid:02d}.npz')
 files=[a.output/f'task{tid:02d}_w{wi}_{mode}_s42.npz' for wi in range(3) for mode in ['normal','black']]
 if not all(f.exists() and f.with_suffix('.json').exists() for f in files):continue
 frames=[];diagnostics=[]
 for wi in range(3):
  maps={mode:np.load(a.output/f'task{tid:02d}_w{wi}_{mode}_s42.npz') for mode in ['normal','black']}
  for mode in ['normal','black']:
   npz=maps[mode]
   for budget in [.1,.2,.3,.5]:
    sheet=Image.new('RGB',(448*5,256*4),'#202020');draw=ImageDraw.Draw(sheet)
    for t in range(1,5):
     base=rgbpair(data['rgb'][wi,t*4])
     for j,(key,label) in enumerate([('attention','A: Attention'),('difference','A: Temporal difference'),('A','A: Combined'),('B','B: 1 vs 10 steps'),('random','Random')]):
      m=npz['map_'+key];pane=overlay(base,m[t],topmask(m,budget)[t]);x,y=j*448,(t-1)*256
      draw.text((x+4,y+4),f'{label} | t~{t*.8:.1f}s | Top {budget:.0%}',fill='white');sheet.paste(pane,(x,y+28))
    name=f'task{tid:02d}_w{wi}_{mode}_budget{int(budget*100)}.jpg';sheet.save(a.output/name);diagnostics.append(name)
   # All layer/step combinations on all four future latent planes.
   for t in range(1,5):
    sheet=Image.new('RGB',(1792,768),'#202020');draw=ImageDraw.Draw(sheet);base=rgbpair(data['rgb'][wi,t*4])
    for si,step in enumerate([0,4,9]):
     for li,layer in enumerate([9,19,29,39]):
      key=f's{step}_l{layer}';m=ranks(npz[key]);x,y=li*448,si*256
      draw.text((x+4,y+4),f'Action step {step+1}, layer {layer+1}, video latent {t}',fill='white');sheet.paste(overlay(base,m[t]),(x,y+28))
    name=f'task{tid:02d}_w{wi}_{mode}_attention_t{t}.jpg';sheet.save(a.output/name);diagnostics.append(name)
  for f in range(17):
   t=0 if f==0 else 1+(f-1)//4
   canvas=Image.new('RGB',(1344,576),'#202020');draw=ImageDraw.Draw(canvas)
   draw.text((8,6),f'Task {tid:02d} | window {wi+1}/3 | source t={data["ids"][wi,f]/20:.2f}s | horizon +{f*.2:.1f}s',fill='white')
   draw.text((8,24),'Real RGB overlays | warmer = higher within-sample rank | white boundary = Top 20% future tokens',fill='white')
   for row,mode in enumerate(['normal','black']):
    base=rgbpair(data['rgb'][wi,f]);y=48+row*260
    draw.text((8,y),f'{mode.upper()} input | primary + wrist; displayed wrist is real RGB even when model receives BLACK',fill='orange' if mode=='black' else 'white')
    for col,(name,label) in enumerate([(None,'Original RGB'),('A','A: Attention x (1 + Temporal difference)'),('B','B: Single / multi-step difference')]):
     draw.text((448*col+8,y+16),label + (' [Action mask: invisible]' if name=='A' and t>=3 else ''),fill='white')
     pane=base if name is None or t==0 else overlay(base,maps[mode]['map_'+name][t],topmask(maps[mode]['map_'+name],.2)[t])
     canvas.paste(pane,(448*col,y+34))
   if f==0:draw.text((8,564),'Current conditioning frame: no future-region score displayed',fill='orange')
   frames.append(canvas)
 name=f'task{tid:02d}_overlays';save_mp4(frames,str(a.output/f'{name}.mp4'),fps=5);frames[25].save(a.output/f'{name}.jpg')
 diagnostics_html='<meta charset="utf-8"><style>body{background:#181818;color:white}img{max-width:100%}a{color:lightblue}</style><h1>信号、预算与层/步骤诊断</h1>'+''.join(f'<p>{n}</p><a href="{n}"><img loading="lazy" src="{n}"></a>' for n in diagnostics)
 (a.output/f'task{tid:02d}_diagnostics.html').write_text(diagnostics_html)
 links.append(f'<h2>Task {tid:02d}: {str(data["language"])}</h2><p><a href="{name}.mp4">视频</a> · <a href="task{tid:02d}_diagnostics.html">分信号、预算、注意力层/步骤诊断</a></p><video controls preload="none" poster="{name}.jpg" src="{name}.mp4"></video>')
 print('Rendered',tid,flush=True)
for f in sorted(a.output.glob('task*_s*.json')):reports.append(json.loads(f.read_text()))
summary={'runs':len(reports),'primary_seed_runs':sum(r['seed']==42 for r in reports),'by_mode':{},'stability':[]}
for mode in ['normal','black']:
 rs=[r for r in reports if r['mode']==mode and r['seed']==42]
 if not rs:continue
 summary['by_mode'][mode]={'mean_seconds':float(np.mean([r['timing']['seconds'] for r in rs])),'mean_diagnostic_seconds':float(np.mean([r['timing']['diagnostic_seconds'] for r in rs])),'peak_allocated_GiB':max(r['timing']['peak_allocated_GiB'] for r in rs),'selection':{},'correlation_with_B':{}}
 for key in rs[0]['metrics']['selection']:
  summary['by_mode'][mode]['selection'][key]={metric:np.mean([r['metrics']['selection'][key][metric] for r in rs],axis=0).tolist() for metric in rs[0]['metrics']['selection'][key]}
 for key in ['attention','difference','A']:
  values=[r['metrics']['correlation_with_B'][key] for r in rs if r['metrics']['correlation_with_B'][key] is not None]
  summary['by_mode'][mode]['correlation_with_B'][key]=float(np.mean(values)) if values else None
 for tid in range(10):
  ref=a.output/f'task{tid:02d}_w1_{mode}_s42.npz'
  if not ref.exists():continue
  ref=np.load(ref)
  for seed in [43,44]:
   path=a.output/f'task{tid:02d}_w1_{mode}_s{seed}.npz'
   if not path.exists():continue
   run=np.load(path)
   for key in ['attention','difference','A','B']:
    m=topmask(ref['map_'+key],.2);n=topmask(run['map_'+key],.2)
    summary['stability'].append(dict(task=tid,mode=mode,seed=seed,signal=key,top20_iou=float((m&n).sum()/(m|n).sum())))
(a.output/'summary.json').write_text(json.dumps(summary,indent=2))
(a.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>VPP2 A/B 区域热力图</title><style>body{background:#181818;color:#eee;font:16px sans-serif;margin:24px}video{width:100%;max-width:1344px}a{color:lightblue}</style><h1>原始 RGB 上的 A/B 区域热力图</h1><p>每任务依次播放开头、中间、末尾三个独立窗口，不是连续轨迹。每行：原始双视角 RGB | A 组合信号 | B 单步/多步差异。上行正常输入，下行腕部黑图输入。下行仍以真实腕部 RGB 展示位置，模型未见该腕部图。热力图由当前观测产生，真实未来只作展示。</p><p>暖色表示样本内排名较高，不代表动作收益或 A/B 绝对分数可比较。白线为未来全部时间层、双视角联合 Top 20% 的边界。第0帧不显示未来分数；其余每4帧对应一个 latent 时间层。B 是同一原版权重的1步/10步差异，不是独立 Teacher–Student 模型。</p><p>原版Action仅可见前3个latent时间层（含当前帧）；后两个未来层的A为空白是mask限制，不代表不重要。B覆盖全部未来层。</p><p><a href="summary.json">统计汇总</a> · <a href="manifest.json">配置</a></p>'+''.join(links))
print('SUMMARY',len(reports),flush=True)
