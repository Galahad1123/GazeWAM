"""Extract one official demo per task with validated HTTP byte ranges, not full downloads."""
import argparse
import os
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import time

import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from paths import ANNOTATION_ROOT as ROOT
REPO = 'yifengzhu-hf/LIBERO-datasets'
REVISION = 'f13aa24a3da8c43c7225569f28c562979fa0e35a'
ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com').rstrip('/')


def session():
    s = requests.Session()
    s.trust_env = True
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    return s


class RangeFile(io.RawIOBase):
    def __init__(self, url, size, block=128*1024):
        self.url, self.size, self.block = url, size, block
        self.pos, self.download_bytes, self.requests = 0, 0, 0
        self.cache = {}
        self.s = session()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.size) + offset
        if self.pos < 0: raise ValueError('negative offset')
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos+n)
        chunks = []
        while self.pos < end:
            b = self.pos // self.block
            start = b*self.block
            if b not in self.cache:
                stop = min(start+self.block, self.size)-1
                # Vary query as well as Range to avoid proxy/CDN cache collisions.
                r = self.s.get(self.url+f'?range_start={start}', headers={'Range':f'bytes={start}-{stop}', 'Accept-Encoding':'identity'}, timeout=90)
                r.raise_for_status()
                expected = f'bytes {start}-{stop}/{self.size}'
                if r.status_code != 206 or r.headers.get('Content-Range') != expected or len(r.content) != stop-start+1:
                    raise IOError(f'Invalid range response: {r.status_code} {r.headers.get("Content-Range")} expected {expected}')
                self.cache[b] = r.content
                self.download_bytes += len(r.content)
                self.requests += 1
            count = min(end-self.pos, self.block-(self.pos-start))
            chunks.append(self.cache[b][self.pos-start:self.pos-start+count])
            self.pos += count
        return b''.join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def extract(entry):
    name = Path(entry['path']).stem.removesuffix('_demo')
    dest = ROOT/'source_demos'/name
    if (dest/'source.json').exists():
        return json.loads((dest/'source.json').read_text())
    dest.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    url = f'{ENDPOINT}/datasets/{REPO}/resolve/{REVISION}/{entry["path"]}'
    remote = RangeFile(url, entry['size'])
    with h5py.File(remote, 'r') as f:
        d = f['data/demo_0']
        print('READ', name, {k:list(d[k].shape) for k in ('states','actions')}, flush=True)
        states = d['states'][:]
        arrays = dict(states=states, actions=d['actions'][:])
        for k in ['ee_pos','ee_ori','gripper_states','joint_states']:
            if k in d['obs']: arrays[k] = d['obs'][k][:]
        # A few source frames permit explicit alignment checks without downloading all RGB.
        ids = np.unique(np.linspace(0, len(states)-1, 5).astype(int))
        arrays['reference_indices'] = ids
        arrays['reference_rgb'] = np.stack([d['obs/agentview_rgb'][int(i)] for i in ids])
        xml = d.attrs['model_file']
        if isinstance(xml, bytes): xml = xml.decode()
        attrs = {k: str(v) for k,v in f['data'].attrs.items()}
        rgb_shape = list(d['obs/agentview_rgb'].shape)
    np.savez_compressed(dest/'trajectory.npz', **arrays)
    (dest/'model.xml').write_text(xml)
    meta = dict(repository=REPO, revision=REVISION, path=entry['path'], url=url,
                demo='demo_0', samples=len(states), source_rgb_shape=rgb_shape,
                source_bytes=entry['size'], fetched_bytes=remote.download_bytes,
                range_requests=remote.requests, elapsed_s=time.perf_counter()-start,
                states_sha256=hashlib.sha256(states.tobytes()).hexdigest(), dataset_attrs=attrs)
    (dest/'source.json').write_text(json.dumps(meta, indent=2))
    print('DONE', name, f'{remote.download_bytes/1e6:.2f} MB / {meta["elapsed_s"]:.1f}s', flush=True)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--match', default='')
    args = p.parse_args()
    s = session()
    r = s.get(f'{ENDPOINT}/api/datasets/{REPO}/tree/{REVISION}/libero_10', timeout=60)
    r.raise_for_status()
    entries = [x for x in r.json() if x['path'].endswith('.hdf5') and args.match in x['path']]
    (ROOT/'source_demos').mkdir(parents=True,exist_ok=True)
    (ROOT/'source_demos'/'catalog.json').write_text(json.dumps(entries, indent=2))
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(extract, entries))
    print('TOTAL', sum(x['samples'] for x in results), 'frames;', sum(x['fetched_bytes'] for x in results)/1e6, 'MB', flush=True)


if __name__ == '__main__': main()
