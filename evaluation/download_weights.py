"""Fetch pinned public inference assets, preferring hf-mirror, with resumable caches."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import urllib.request

for key in ('ALL_PROXY', 'all_proxy'):
    os.environ.pop(key, None)
for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
    os.environ[key] = 'http://127.0.0.1:7897'
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
from huggingface_hub import HfApi, snapshot_download

ROOT = Path('/home/hello/lizk/models')
JOBS = [
    ('nvidia/GR00T-N1.7-LIBERO', 'GR00T-N1.7-LIBERO', ['libero_10/*.json', 'libero_10/*.safetensors', 'README.md', 'LICENSE']),
    ('yuanty/fastwam', 'fastwam', ['libero_uncond_2cam224*', 'README.md']),
    ('OpenWAM-Stanford/OpenWAM-VTA-LIBERO10', 'OpenWAM-VTA-LIBERO10', ['*']),
    ('Haodong082399/VPP2', 'VPP2', ['checkpoints/libero/*', 'checkpoints/Wan2.1-I2V-14B-480P/*', 'config.json', 'README.md']),
    ('Wan-AI/Wan2.2-TI2V-5B', 'Wan2.2-TI2V-5B', ['*']),
    ('Wan-AI/Wan2.1-T2V-1.3B', 'Wan2.1-tokenizer', ['google/*']),
]

def fetch(job):
    repo, directory, patterns = job
    dest = ROOT / directory
    dest.mkdir(parents=True, exist_ok=True)
    pin = dest / 'download_source.json'
    revision = json.loads(pin.read_text())['revision'] if pin.exists() else None
    for endpoint in ('https://hf-mirror.com', 'https://huggingface.co'):
        try:
            if revision is None:
                revision = HfApi(endpoint=endpoint).model_info(repo).sha
            pin.write_text(json.dumps(dict(repo=repo, revision=revision, endpoint=endpoint), indent=2))
            print('START', repo, revision, endpoint, flush=True)
            snapshot_download(repo, revision=revision, endpoint=endpoint, local_dir=dest,
                              allow_patterns=patterns, max_workers=2)
            (dest / 'DOWNLOAD_COMPLETE').write_text(revision + '\n')
            print('COMPLETE', repo, flush=True)
            return
        except Exception as exc:
            print('ERROR', repo, endpoint, repr(exc), flush=True)
    raise RuntimeError('Download failed: ' + repo)

def pi05():
    prefix = 'checkpoints/pi05_libero/'
    url = 'https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=' + prefix
    items = json.load(urllib.request.urlopen(url, timeout=60))
    if items.get('nextPageToken'):
        raise RuntimeError('Unexpected paginated GCS manifest')
    dest = ROOT / 'pi05_libero'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'download_source.json').write_text(json.dumps(items, indent=2))
    def get(item):
        target = dest / item['name'][len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != int(item['size']):
            subprocess.run(['curl', '-fL', '--retry', '10', '--retry-all-errors', '--retry-delay', '3', '-C', '-',
                            '--output', str(target), item['mediaLink']], check=True)
        import hashlib, base64
        digest = hashlib.md5()
        with target.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if item.get('md5Hash'):
            actual = base64.b64encode(digest.digest()).decode()
            expected = item['md5Hash']
        else:
            import google_crc32c
            crc = google_crc32c.Checksum()
            with target.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    crc.update(block)
            actual = base64.b64encode(crc.digest()).decode()
            expected = item['crc32c']
        if actual != expected:
            raise RuntimeError('GCS checksum mismatch: ' + str(target))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get, items['items']))
    (dest / 'DOWNLOAD_COMPLETE').write_text('GCS generations and MD5/CRC32C verified\n')
    print('COMPLETE pi05_libero', flush=True)

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        import sys
        futures = ([] if '--hf-only' in sys.argv else [pool.submit(pi05)]) + ([] if '--pi-only' in sys.argv else [pool.submit(fetch, j) for j in JOBS])
        errors = []
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError(errors)
