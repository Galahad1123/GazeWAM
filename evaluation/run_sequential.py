"""Durable, resumable five-group LIBERO evaluation; one policy on GPU at a time."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import numpy as np
from transport import Client

CODE = Path(__file__).resolve().parent
GROUPS = [('pi05_black','pi05','black'), ('pi05_mask','pi05','mask'),
          ('fastwam_black','fastwam','black'), ('openwam_black','openwam','black'),
          ('vpp2_black','vpp2','black')]
AVAILABLE = {name:(name,model,mode) for name,model,mode in GROUPS}
AVAILABLE.update({m+'_full':(m+'_full',m,'full') for m in ('pi05','fastwam','vpp2')})

def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

def progress(directory):
    episodes = [json.loads(p.read_text()) for p in sorted(directory.glob('task*_episode*.json'))]
    return dict(completed_episodes=len(episodes), successes=sum(x['success'] for x in episodes),
                completed_control_steps=sum(x['steps'] for x in episodes))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--groups', nargs='+', choices=AVAILABLE, default=[g[0] for g in GROUPS])
    p.add_argument('--episodes', type=int, default=50)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    hashes = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(CODE.iterdir())
              if f.suffix in ('.py','.json','.yaml')}
    groups = [AVAILABLE[g] for g in args.groups]
    if not 1 <= args.episodes <= 50:
        raise ValueError('episodes must be 1..50')
    specification = dict(groups=groups, tasks=list(range(10)), init_state_indices=list(range(args.episodes)),
        max_control_steps=700, settle_steps=10, policy_seed='42 + task_id * 50 + episode',
        environment_seed=42, source_sha256=hashes,
        versions=json.loads((CODE.parent/'artifacts/code_versions.json').read_text()))
    manifest = root/'experiment.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(specification)):
        raise ValueError('Existing batch has a different protocol or code; use a new output directory')
    save(manifest, specification)
    state = dict(pid=os.getpid(), status='running', groups={}, started_at=time.time())
    status_path = root/'status.json'
    save(status_path,state)
    for name, model, mode in groups:
        directory = root/name
        directory.mkdir(exist_ok=True)
        entry = dict(model=model, wrist_mode=mode, status='loading', expected_episodes=10*args.episodes,
                     started_at=time.time(), **progress(directory))
        state['groups'][name] = entry
        state['current_group'] = name
        save(status_path,state)
        server = client = None
        server_log = (directory/'server.log').open('a')
        client_log = (directory/'client.log').open('a')
        try:
            for filename, digest in hashes.items():
                if hashlib.sha256((CODE/filename).read_bytes()).hexdigest() != digest:
                    raise RuntimeError('Evaluation source changed during batch: '+filename)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            server = subprocess.Popen([sys.executable,str(CODE/'launch_policy.py'),model,
                '--wrist-mode',mode,'--port',str(port)],stdout=server_log,stderr=subprocess.STDOUT)
            entry['server_pid'] = server.pid
            gpu = dict(source='nvidia-smi policy PID used_memory', interval_seconds=2,
                       sampled_peak_mib=0, latest_mib=0, sample_count=0, sampling_errors=0)
            previous = directory/'gpu_memory.json'
            if previous.exists():
                gpu['sampled_peak_mib'] = json.loads(previous.read_text())['sampled_peak_mib']
            def sample():
                try:
                    output = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory',
                        '--format=csv,noheader,nounits'],text=True,timeout=5)
                    gpu['latest_mib'] = sum(int(line.split(',')[1]) for line in output.splitlines()
                                             if int(line.split(',')[0]) == server.pid)
                    gpu['sampled_peak_mib'] = max(gpu['sampled_peak_mib'],gpu['latest_mib'])
                    gpu['sample_count'] += 1
                except Exception:
                    gpu['sampling_errors'] += 1
                gpu['updated_at'] = time.time()
                save(directory/'gpu_memory.json',gpu)
            rpc = Client(port)
            deadline = time.monotonic()+1200
            while True:
                sample()
                if server.poll() is not None:
                    raise RuntimeError('Policy server exited during loading; see server.log')
                try:
                    metadata = rpc.call('metadata')
                    break
                except (ConnectionError, OSError):
                    if time.monotonic()>deadline:
                        raise TimeoutError('Policy startup exceeded 20 minutes')
                    time.sleep(2)
            assert metadata['model']==model and metadata.get('wrist_mode','black')==mode
            gpu['after_load_mib'] = gpu['latest_mib']
            entry.update(status='evaluating', load_seconds=time.time()-entry['started_at'])
            save(status_path,state)
            client = subprocess.Popen([sys.executable,str(CODE/'client.py'),'--model',model,
                '--wrist-mode',mode,'--port',str(port),'--output',str(directory),
                '--tasks','0,1,2,3,4,5,6,7,8,9','--episodes',str(args.episodes)],stdout=client_log,stderr=subprocess.STDOUT,
                env={**os.environ,'PYTHONUNBUFFERED':'1'})
            entry['client_pid'] = client.pid
            last_progress = 0
            while client.poll() is None:
                sample()
                if server.poll() is not None:
                    raise RuntimeError('Policy server exited during evaluation')
                if time.monotonic()-last_progress>10:
                    entry.update(progress(directory), gpu_peak_mib=gpu['sampled_peak_mib'], updated_at=time.time())
                    save(status_path,state)
                    last_progress = time.monotonic()
                time.sleep(2)
            sample()
            if client.returncode:
                raise RuntimeError(f'Client failed with exit code {client.returncode}; see client.log')
            entry.update(progress(directory))
            if entry['completed_episodes'] != 10*args.episodes:
                raise RuntimeError('Group did not complete all requested episodes')
            episodes = [json.loads(p.read_text()) for p in directory.glob('task*_episode*.json')]
            summary = json.loads((directory/'summary.json').read_text())
            summary['per_task'] = {str(i):dict(episodes=args.episodes,successes=sum(e['success'] for e in episodes if e['task_id']==i),
                success_rate=sum(e['success'] for e in episodes if e['task_id']==i)/args.episodes) for i in range(10)}
            for field in ('infer_seconds','policy_seconds'):
                times = np.asarray([t for e in episodes for t in e[field]])
                summary[field] = dict(count=len(times),mean=float(times.mean()),median=float(np.median(times)),
                    p95=float(np.quantile(times,.95)),maximum=float(times.max()))
            summary['gpu_memory'] = gpu
            save(directory/'summary.json',summary)
            entry.update(status='complete', success_rate=summary['success_rate'])
        except Exception as exc:
            entry.update(status='failed', error=repr(exc))
            traceback.print_exc()
        finally:
            stop(client)
            stop(server)
            server_log.close()
            client_log.close()
            entry['ended_at'] = time.time()
            save(status_path,state)
        print(name,entry['status'],flush=True)
    state['status'] = 'complete' if all(e['status']=='complete' for e in state['groups'].values()) else 'completed_with_errors'
    state['ended_at'] = time.time()
    save(status_path,state)

if __name__ == '__main__':
    def terminate(signum, frame):
        raise KeyboardInterrupt('Batch interrupted')
    signal.signal(signal.SIGTERM,terminate)
    main()
