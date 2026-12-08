"""Four existing ROI systems: matched and native budgets on 150 validation windows."""
import argparse,csv,html,json,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

def raster(box):
 box=np.asarray(box);g=np.arange(14)/14
 return (g[:,None]<box[3])&(g[:,None]+1/14>box[1])&(g[None,:]<box[2])&(g[None,:]+1/14>box[0])
def top(x,k):
 m=np.zeros(x.size,bool);m[np.argsort(-x.ravel(),kind='stable')[:k]]=True;return m.reshape(x.shape)
def scores(p,g):
 i=int((p&g).sum());u=int((p|g).sum());pn=int(p.sum());gn=int(g.sum())
 return dict(iou=i/u if u else 1.,recall=i/gn if gn else 1.,precision=i/pn if pn else float(gn==0),area=pn/p.size,selected_tokens=pn,gt_tokens=gn)
def summarize(rows):
 groups={}
 for r in rows:
  key=(r['scope'],r['condition'],r['budget'],r['method']);groups.setdefault(key,[]).append(r)
 result=[]
 for key,rs in groups.items():
  assert len(rs)==150,(key,len(rs))
  entry=dict(zip(['scope','condition','budget','method'],key));entry['windows']=len(rs);entry['task_means']={}
  for metric in ['iou','recall','precision','area']:
   means=[float(np.mean([r[metric] for r in rs if r['task']==t])) for t in range(10)]
   entry[metric]=float(np.mean(means));entry[metric+'_task_std']=float(np.std(means));entry['task_means'][metric]=means
  result.append(entry)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output;fig=out/'figures';fig.mkdir(exist_ok=True);rows=[];links=[]
 for demo in range(45,50):
  for tid in range(10):
   d=np.load(a.inputs/f'demo{demo:03d}'/f'task{tid:02d}.npz')
   report=json.loads((a.inputs/f'demo{demo:03d}'/f'task{tid:02d}.json').read_text());assert report['main_pixel_max_error']==0
   for wi in range(3):
    h=np.load(out/'heads'/f'demo{demo:03d}'/f'task{tid:02d}_w{wi}.npz');assert int(h['start'])==int(d['starts'][wi])
    query=raster(h['query500']);k=int(query.sum());assert k>0
    boxes=d['boxes'][wi]/256
    union=raster([boxes[:,0].min(),boxes[:,1].min(),boxes[:,2].max(),boxes[:,3].max()])
    temporal=np.array([np.logical_or.reduce([raster(b) for b in boxes[1+4*t:5+4*t]]) for t in range(2)])
    for condition in ['normal','black']:
     stem=f'task{tid:02d}_w{wi}_{condition}_s42';z=np.load(out/'signals'/f'demo{demo:03d}'/(stem+'.npz'));r=json.loads((out/'signals'/f'demo{demo:03d}'/(stem+'.json')).read_text());assert r['start']==int(d['starts'][wi])
     attention=z['raw_attention'][1:3,:,:14];diff=z['raw_B'][1:3,:,:14];assert not z['raw_attention'][3:].any()
     spatial={'query500':query,'mask300':h['mask300'],'mask500':h['mask500'],'attention':attention.mean(0),'difference':diff.mean(0),'difference_full':z['raw_B'][1:,:,:14].mean(0)}
     tm={'query500':np.stack([query]*2),'mask300':np.stack([h['mask300']]*2),'mask500':np.stack([h['mask500']]*2),'attention':attention,'difference':diff}
     displayed={}
     for scope,truth,maps in [('union',union,spatial),('temporal',temporal,tm)]:
      for budget in ['query_matched','native']:
       for method,values in maps.items():
        if method=='query500':pred=values
        elif method.startswith('mask') and budget=='native':pred=values>=.5
        else:
         n=k if budget=='query_matched' else math.ceil(196*.2)
         pred=top(values,n) if scope=='union' else np.stack([top(x,n) for x in values])
        assert pred.dtype==bool and pred.shape==truth.shape
        if budget=='query_matched':assert pred.sum()==k*(2 if scope=='temporal' else 1)
        row=dict(demo=demo,task=tid,window=wi,start=int(d['starts'][wi]),scope=scope,condition=condition,budget=budget,method=method,**scores(pred,truth));rows.append(row)
        if budget=='query_matched':displayed[(scope,method)]=(pred,row)
     canvas=Image.new('RGB',(1344,798),'#202020');draw=ImageDraw.Draw(canvas)
     labels=['RGB','GT','Query500','Mask300','Attention','1/10-step difference']
     for ri,scope in enumerate(['union','temporal','temporal']):
      t=ri-1;frame=0 if ri==0 else ri*4;base=Image.fromarray(d['rgb'][wi,frame,0]).resize((224,224),Image.Resampling.BILINEAR);truth=union if ri==0 else temporal[t];y=ri*266
      draw.text((5,y+3),f'demo{demo} task{tid:02d} window{wi} | {condition} | '+('3.2s enclosing union' if ri==0 else f'future latent {ri}')+f' | K={k}/196',fill='white')
      panes=[(base.copy(),None),(base.copy(),truth)]
      for name in ['query500','mask300','attention','difference']:
       m,row=displayed[(scope,name)];panes.append((base.copy(),m if ri==0 else m[t]))
      for col,(im,mask) in enumerate(panes):
       if mask is not None:
        big=np.repeat(np.repeat(mask,16,0),16,1);arr=np.array(im);color=np.array([0,230,100]) if col==1 else np.array([255,80,30]);arr[big]=(.65*arr[big]+.35*color).astype('uint8');im=Image.fromarray(arr)
       draw.text((col*224+4,y+20),labels[col],fill='white');canvas.paste(im,(col*224,y+40))
     fname=f'demo{demo}_task{tid:02d}_w{wi}_{condition}.jpg';canvas.save(fig/fname);links.append(dict(demo=demo,task=tid,window=wi,condition=condition,image='figures/'+fname))
 summary=summarize(rows)
 with (out/'per_window.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 (out/'per_window.json').write_text(json.dumps(rows,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2))
 manifest=dict(split='validation, not independent test',demos=list(range(45,50)),tasks=list(range(10)),windows=150,conditions=['normal','black'],query='Video LoRA500 + Query500, duplicated primary RGB, seed42 sigma3',mask='same video features; Mask300 primary, Mask500 supplementary',attention='original Video/Action, Action first step layers10/20/30/40 average, seed42/video43 sigma5',difference='same original weights 1 vs10 final latent channel MSE',grid=[14,14],view='primary only',halo=0,union_gt='enclosing union of all 17 final expanded boxes',temporal_gt='OR of per-frame rasterized boxes in each of first two future latent groups',matched_budget='per-window query token count K; each future plane gets K',native_budget='query box; masks threshold0.5; attention/difference top20% per plane',aggregation='within-task mean over15 windows, then equal-task mean; population std across10 task means',scope_limitation='Existing systems differ in backbone, conditioning, noise and supervision; not a controlled architecture ablation')
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
 head=['<!doctype html><meta charset="utf-8"><title>四方案验证集比较</title><style>body{font:16px sans-serif;background:#171b22;color:#eee;margin:24px}a{color:#9cf}table{border-collapse:collapse}td,th{border:1px solid #555;padding:8px}img{max-width:100%}</style><h1>demo45–49：四种现有选区方案比较</h1><p>50条验证轨迹，150窗口。不是独立测试集；不同方法的权重、输入和训练目标不同。仅评价主视角14×14网格。Attention为纯注意力，不混入时间差异。</p><p>并集口径：原有3.2秒包围并集标签；时空口径：前两个未来层的逐帧框掩码并集。匹配预算时所有方法使用Query框的K个token（时空口径每层K个）。Mask500及B全时间平均为附加对照。</p><p><a href="summary.json">完整统计及任务间标准差</a> · <a href="per_window.csv">逐窗口CSV</a> · <a href="manifest.json">配置与限制</a></p>']
 for scope in ['union','temporal']:
  for condition in ['normal','black']:
   for budget in ['query_matched','native']:
    head.append(f'<h2>{scope} / {condition} / {budget}</h2><table><tr><th>方法</th><th>IoU</th><th>召回率</th><th>精确率</th><th>选中比例</th></tr>')
    for r in summary:
     if (r['scope'],r['condition'],r['budget'])==(scope,condition,budget):head.append('<tr><td>'+r['method']+'</td>'+''.join(f'<td>{r[k]:.2%}</td>' for k in ['iou','recall','precision','area'])+'</tr>')
    head.append('</table>')
 for demo in range(45,50):
  head.append(f'<h2>demo {demo} 可视化</h2><p>每幅图：原RGB、GT、Query、Mask300、Attention、差异图。三行依次为空间并集、未来层1、未来层2，使用匹配预算；橙色为预测选区。</p>')
  for item in links:
   if item['demo']==demo:head.append(f'<details><summary>task{item["task"]:02d} window{item["window"]} {item["condition"]}</summary><a href="{item["image"]}"><img loading="lazy" src="{item["image"]}"></a></details>')
 (out/'index.html').write_text('\n'.join(head))
 (out/'DONE.json').write_text(json.dumps(dict(status='complete',episodes=50,windows=150,conditions=2,head_outputs=150,original_outputs=300,metric_rows=len(rows),visualizations=len(links)),indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
