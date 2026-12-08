"""Resumable state-only extraction for all 500 official LIBERO-10 demonstrations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import h5py
import numpy as np
from fetch_demos import ROOT, REPO, REVISION, ENDPOINT, RangeFile

from paths import FOCUS_DATASET as DATASET


class CachedRanges(RangeFile):
    def __init__(self,url,size,directory):
        super().__init__(url,size,block=65536)
        self.directory=directory;directory.mkdir(parents=True,exist_ok=True)
        self.cdn=None
        self.prefetch_pool=ThreadPoolExecutor(4)

    def get_block(self,b):
        start=b*self.block;stop=min(start+self.block,self.size)-1
        filename=self.directory/f'{start:012d}.bin'
        if filename.exists() and filename.stat().st_size==stop-start+1:
            return filename.read_bytes()
        expected=f'bytes {start}-{stop}/{self.size}'
        headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'}
        data=None
        if self.cdn:
            try:
                with self.s.get(self.cdn,headers=headers,timeout=40,stream=True) as r:
                    if r.status_code==206 and r.headers.get('Content-Range')==expected:
                        data=r.content
            except Exception:pass
        if data is None:
            with self.s.get(self.url+f'?range_start={start}&range_end={stop}',headers=headers,timeout=90,stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=expected:
                    raise IOError(f'Invalid range at {start}: {r.status_code} {r.headers.get("Content-Range")}')
                data=r.content;self.cdn=r.url
        if len(data)!=stop-start+1:raise IOError(f'Truncated block {start}')
        temp=filename.with_suffix('.partial');temp.write_bytes(data);temp.replace(filename)
        self.download_bytes+=len(data);self.requests+=1
        return data

    def read(self,n=-1):
        end=self.size if n<0 else min(self.size,self.pos+n);chunks=[]
        missing=[b for b in range(self.pos//self.block,(end+self.block-1)//self.block) if b not in self.cache]
        if len(missing)>1:
            for b,data in zip(missing,self.prefetch_pool.map(self.get_block,missing)):self.cache[b]=data
        while self.pos<end:
            b=self.pos//self.block;start=b*self.block;stop=min(start+self.block,self.size)-1
            if b not in self.cache:
                self.cache[b]=self.get_block(b)
            count=min(end-self.pos,self.block-(self.pos-start))
            chunks.append(self.cache[b][self.pos-start:self.pos-start+count]);self.pos+=count
        return b''.join(chunks)


def extract_task(tid,root):
    task=json.loads((ROOT/'pilot_v1'/f'task_{tid:02d}'/'cache.json').read_text())
    catalog=json.loads((ROOT/'source_demos/catalog.json').read_text())
    entry=next(e for e in catalog if Path(e['path']).stem==task['task_name']+'_demo')
    dest=root/'source'/f'task_{tid:02d}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'task.json').exists() and len(list(dest.glob('demo_*/source.json')))==50:
        return json.loads((dest/'task.json').read_text())
    url=f'{ENDPOINT}/datasets/{REPO}/resolve/{REVISION}/{entry["path"]}'
    remote=CachedRanges(url,entry['size'],root/'download_cache'/f'task_{tid:02d}')
    start=time.perf_counter();total=0
    with h5py.File(remote,'r') as f:
        keys=sorted([k for k in f['data'] if k.startswith('demo_')],key=lambda k:int(k.split('_')[1]))
        assert len(keys)==50
        attrs={k:str(v) for k,v in f['data'].attrs.items()}
        for key in keys:
            number=int(key.split('_')[1]);episode=dest/f'demo_{number:03d}';episode.mkdir(exist_ok=True)
            if (episode/'source.json').exists():
                total+=json.loads((episode/'source.json').read_text())['frames'];continue
            d=f['data'][key];states=d['states'][:];actions=d['actions'][:]
            arrays=dict(states=states,actions=actions)
            if 'ee_pos' in d['obs']:arrays['reference_post_action_ee_pos']=d['obs/ee_pos'][:]
            xml=d.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
            assert states.shape[0]==actions.shape[0] and np.isfinite(states).all() and np.isfinite(actions).all()
            temp=episode/'trajectory.partial'
            with temp.open('wb') as handle:np.savez_compressed(handle,**arrays)
            temp.replace(episode/'trajectory.npz');(episode/'model.xml').write_text(xml)
            meta=dict(task_id=tid,task_name=task['task_name'],language=task['language'],demo_id=number,
                      source_demo=key,frames=len(states),repository=REPO,revision=REVISION,path=entry['path'],
                      states_sha256=hashlib.sha256(states.tobytes()).hexdigest(),actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest())
            temp=episode/'source.partial';temp.write_text(json.dumps(meta,indent=2));temp.replace(episode/'source.json')
            total+=len(states)
            print(json.dumps(dict(event='source_episode',task=tid,demo=number,frames=len(states),download_MB=round(remote.download_bytes/1e6,2),seconds=round(time.perf_counter()-start,1))),flush=True)
        assert total==int(attrs['total'])
    report=dict(task_id=tid,episodes=len(keys),frames=total,source_file_bytes=entry['size'],dataset_attrs=attrs,
                new_download_bytes=remote.download_bytes,range_requests=remote.requests,elapsed_s=time.perf_counter()-start)
    (dest/'task.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(event='source_task_complete',task=tid,frames=total)),flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DATASET);p.add_argument('--workers',type=int,default=10)
    p.add_argument('--tasks',nargs='+',type=int,default=list(range(10)));args=p.parse_args();args.root.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();reports=[];errors=[]
    # h5py's process-wide lock otherwise serializes HTTP callbacks across tasks.
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures={pool.submit(extract_task,i,args.root):i for i in args.tasks}
        for future in as_completed(futures):
            try:reports.append(future.result())
            except Exception as e:
                errors.append(dict(task_id=futures[future],error=repr(e)));print('FETCH_ERROR',errors[-1],flush=True)
    result=dict(tasks=reports,errors=errors,elapsed_s=time.perf_counter()-start)
    (args.root/'source_fetch_report.json').write_text(json.dumps(result,indent=2))
    if errors:raise RuntimeError(errors)
    print('SOURCE_READY',sum(r['episodes'] for r in reports),sum(r['frames'] for r in reports),flush=True)


if __name__=='__main__':main()
