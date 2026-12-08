"""Resume the exact OpenWAM frontend release from matching ModelScope files."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
from resume_vpp2_modelscope import sha256

ROOT = Path('/home/hello/lizk/models/lingbot-va-base')
HF_REV = '68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c'
MANIFEST = Path(__file__).resolve().parents[1]/'artifacts/lingbot-mirror-manifests.json'

def fetch(pair):
    hf, ms = pair
    name, size, digest = hf['rfilename'], hf['size'], ms['Sha256']
    if size != ms['Size'] or (hf.get('lfs') and hf['lfs']['sha256'] != digest):
        raise ValueError('Mirror mismatch: '+name)
    dest = ROOT/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    cache = ROOT/'.cache/huggingface/download'/Path(name).parent
    partials = list(cache.glob('*'+digest+'*.incomplete'))
    partial = dest if dest.exists() else partials[0] if len(partials)==1 else dest.with_suffix(dest.suffix+'.incomplete')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError('Oversized file: '+name)
    url = 'https://modelscope.cn/api/v1/models/Robbyant/lingbot-va-base/repo?'+urllib.parse.urlencode(dict(Revision=ms['Revision'],FilePath=name))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start, began = offset,time.monotonic()
    with partial.open('ab') as f:
        while offset < size:
            end=min(offset+32*1024*1024,size)-1
            for attempt in range(12):
                try:
                    req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{end}'})
                    with opener.open(req,timeout=60) as response:
                        if response.status == 206:
                            if response.headers.get('Content-Range') != f'bytes {offset}-{end}/{size}':
                                raise RuntimeError('Range mismatch')
                        elif not (response.status==200 and offset==0 and end==size-1):
                            raise RuntimeError('Range not honored')
                        data=response.read(end-offset+2)
                    if len(data)!=end-offset+1:
                        raise RuntimeError('Incomplete range')
                    break
                except Exception as exc:
                    print('RETRY',name,offset,attempt,repr(exc),flush=True)
                    if attempt==11:raise
                    time.sleep(min(2**attempt,30))
            f.write(data);f.flush();offset=end+1
            print(json.dumps(dict(file=name,bytes=offset,total=size,MBps=round((offset-start)/max(time.monotonic()-began,.001)/1e6,2))),flush=True)
    if sha256(partial)!=digest:
        raise RuntimeError('SHA256 mismatch: '+name)
    if not hf.get('lfs'):
        raw=partial.read_bytes()
        git_hash=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if git_hash != hf['blobId']:
            raise RuntimeError('HF Git blob mismatch: '+name)
    if partial!=dest:partial.rename(dest)
    return dict(path=name,size=size,sha256=digest,modelscope_revision=ms['Revision'])

if __name__=='__main__':
    data=json.loads(MANIFEST.read_text())
    ms={x['Path']:x for x in data[0][1]}
    pairs=[(x,ms[x['rfilename']]) for x in data[1][1]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        verified=list(pool.map(fetch,pairs))
    (ROOT/'verified_files.json').write_text(json.dumps(verified,indent=2))
    (ROOT/'DOWNLOAD_COMPLETE').write_text(HF_REV+'\nAll frontend hashes verified against HF and ModelScope\n')
    print('COMPLETE LingBot frontend',flush=True)
