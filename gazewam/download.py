"""Pinned public assets; resumable downloads verified against known local-release hashes."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from urllib.parse import quote
from .paths import ROOT, WORKSPACE, VPP2_WEIGHTS, LIBERO_ASSETS, ensure_libero_assets

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def matches(path, item):
    return path.is_file() and path.stat().st_size == item['size'] and digest(path) == item['sha256']

def curl(url, target):
    subprocess.run(['curl', '--fail', '--location', '--retry', '5', '--retry-delay', '2',
                    '--connect-timeout', '30', '--speed-limit', '1024', '--speed-time', '120',
                    '--continue-at', '-', '--output', str(target), url], check=True)

def weight_urls(pin, item):
    p=quote(item['path'], safe='/')
    ms=pin['modelscope']; hf=pin['huggingface']
    return [f"https://modelscope.cn/api/v1/models/{ms['repo']}/repo?Revision={ms['revision']}&FilePath={p}",
            f"https://hf-mirror.com/{hf['repo']}/resolve/{hf['revision']}/{p}",
            f"https://huggingface.co/{hf['repo']}/resolve/{hf['revision']}/{p}"]

def weights(verify_only=False):
    pin=json.loads((ROOT/'manifests/vpp2_weights.json').read_text())
    for item in pin['files']:
        target=VPP2_WEIGHTS/Path(item['path']).relative_to('checkpoints')
        if matches(target,item): print('VERIFIED',target,flush=True); continue
        if verify_only: raise RuntimeError('Missing or checksum mismatch: '+str(target))
        target.parent.mkdir(parents=True,exist_ok=True)
        partial=target.with_name(target.name+'.partial')
        for url in weight_urls(pin,item):
            try:
                if partial.exists() and partial.stat().st_size>=item['size']:
                    if matches(partial,item): partial.replace(target); break
                    partial.replace(partial.with_name(partial.name+'.bad'))
                print('DOWNLOAD',url,flush=True); curl(url,partial)
                if not matches(partial,item):
                    partial.replace(partial.with_name(partial.name+'.bad'))
                    raise RuntimeError('Checksum mismatch; preserved .bad file')
                partial.replace(target); break
            except (OSError,subprocess.CalledProcessError,RuntimeError) as e: print('SOURCE_FAILED',str(e),flush=True)
        else: raise RuntimeError('All sources failed: '+str(target))
    print('WEIGHTS_VERIFIED',flush=True)

def libero_assets(verify_only=False):
    pin=json.loads((ROOT/'manifests/libero_assets.json').read_text())
    prefix='libero/libero/assets/'
    missing=[x for x in pin['files'] if not matches(LIBERO_ASSETS/x['path'][len(prefix):],x)]
    if not missing:
        ensure_libero_assets(); print('LIBERO_ASSETS_VERIFIED',flush=True);return
    if verify_only: raise RuntimeError(f'Missing or corrupt LIBERO assets: {len(missing)}')
    cache=WORKSPACE/'downloads'; cache.mkdir(parents=True,exist_ok=True)
    archive=cache/f"libero-{pin['revision']}.tar.gz"
    if not archive.exists():
        partial=archive.with_suffix('.partial')
        curl(f"https://codeload.github.com/{pin['repository']}/tar.gz/{pin['revision']}",partial)
        partial.replace(archive)
    expected={x['path']:x for x in missing}
    with tarfile.open(archive,'r:gz') as stream:
        for member in stream:
            rel=member.name.partition('/')[2]
            if rel not in expected: continue
            if not member.isfile(): raise RuntimeError('Expected regular asset file: '+rel)
            target=LIBERO_ASSETS/rel[len(prefix):]; target.parent.mkdir(parents=True,exist_ok=True)
            partial=target.with_name(target.name+'.partial')
            source=stream.extractfile(member)
            with partial.open('wb') as out:
                for block in iter(lambda: source.read(1024*1024),b''): out.write(block)
            if not matches(partial,expected[rel]): raise RuntimeError('Asset checksum mismatch: '+rel)
            partial.replace(target)
    libero_assets(verify_only=True)
