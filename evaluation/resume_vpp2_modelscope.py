"""Resume identical VPP2 bytes from ModelScope, verify the pinned HF release."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path('/home/hello/lizk/models/VPP2')
SHA = '7f7a08073facfd08037801a83ba60ee45cf386599a47679fc91b11ccbdeb15ba'
SIZE = 32789968889
REV = 'c90696675d5799eded08eaa1efd16662cabef5be'
HF_REV = '04824ddb3aae11f13db50984ed7d540c3b77dd9f'
URL = ('https://modelscope.cn/api/v1/models/haodong123/VPP2/repo?Revision='
       + REV + '&FilePath=checkpoints/libero/video_step010000.pt')
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    target = ROOT/'checkpoints/libero/video_step010000.pt'
    partials = list((ROOT/'.cache/huggingface/download/checkpoints/libero').glob('*'+SHA+'*.incomplete'))
    if target.exists():
        partial = target
    elif len(partials) == 1:
        partial = partials[0]
    else:
        raise RuntimeError('Expected exactly one preserved partial file')
    start = offset = partial.stat().st_size
    began = time.monotonic()
    if offset > SIZE:
        raise RuntimeError('Partial file larger than release')
    (ROOT/'modelscope_resume.json').write_text(json.dumps(dict(
        repo='haodong123/VPP2', revision=REV, hf_revision=HF_REV,
        sha256=SHA, initial_bytes=start, source=URL), indent=2))
    with partial.open('ab') as f:
        while offset < SIZE:
            end = min(offset + 32 * 1024 * 1024, SIZE) - 1
            for attempt in range(12):
                try:
                    req = urllib.request.Request(URL, headers={'Range': f'bytes={offset}-{end}'})
                    with opener.open(req, timeout=60) as response:
                        expected = f'bytes {offset}-{end}/{SIZE}'
                        if response.status != 206 or response.headers.get('Content-Range') != expected:
                            raise RuntimeError('Server range mismatch')
                        data = response.read(end-offset+2)
                    if len(data) != end-offset+1:
                        raise RuntimeError('Incomplete range')
                    break
                except Exception as exc:
                    print('RETRY',offset,attempt,repr(exc),flush=True)
                    if attempt == 11:
                        raise
                    time.sleep(min(2**attempt,30))
            f.write(data)
            f.flush()
            offset = end+1
            speed = (offset-start)/max(time.monotonic()-began,.001)
            print(json.dumps(dict(bytes=offset,total=SIZE,MBps=round(speed/1e6,2),
                                  remaining_minutes=round((SIZE-offset)/max(speed,1)/60,1))),flush=True)
    if sha256(partial) != SHA:
        raise RuntimeError('Video SHA256 mismatch; preserved file for inspection')
    if partial != target:
        partial.rename(target)
    # Check every requested release artifact, including the shared encoders.
    api = 'https://hf-mirror.com/api/models/Haodong082399/VPP2/revision/'+HF_REV+'?blobs=true'
    metadata = json.load(urllib.request.urlopen(api,timeout=60))
    verified = []
    for item in metadata['siblings']:
        name = item['rfilename']
        if not (name.startswith(('checkpoints/libero/','checkpoints/Wan2.1-I2V-14B-480P/')) or name in ('config.json','README.md')):
            continue
        path = ROOT/name
        if not path.exists() or path.stat().st_size != item['size']:
            raise RuntimeError('Missing or wrong-size release file: '+name)
        digest = sha256(path)
        if item.get('lfs') and digest != item['lfs']['sha256']:
            raise RuntimeError('Release SHA256 mismatch: '+name)
        verified.append(dict(path=name,size=path.stat().st_size,sha256=digest))
    (ROOT/'verified_files.json').write_text(json.dumps(verified,indent=2))
    (ROOT/'DOWNLOAD_COMPLETE').write_text(HF_REV+'\nModelScope video SHA256 and all LFS hashes verified\n')
    print('COMPLETE VPP2',flush=True)

if __name__ == '__main__':
    main()
