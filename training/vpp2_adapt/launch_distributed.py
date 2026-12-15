"""Explicit single-node Accelerate launcher; ignores user-global launch configs."""
import argparse
import os
from pathlib import Path
import shlex
import socket
import sys
from gazewam import paths as P


def resolve_gpus(spec, inherited=None):
    indices = spec.split(',')
    if not indices or any(not s.isdigit() for s in indices) or len(set(indices)) != len(indices):
        raise ValueError('--gpus requires distinct nonnegative indices, e.g. 0,1')
    if inherited is not None:
        visible = inherited.split(',') if inherited else []
        if any(int(i) >= len(visible) for i in indices):
            raise ValueError('--gpus indices are relative to inherited CUDA_VISIBLE_DEVICES')
        return ','.join(visible[int(i)] for i in indices)
    return ','.join(indices)


def command(gpus, port, arguments):
    count = len(gpus.split(','))
    cmd = [str(P.POLICY_PYTHON), '-m', 'accelerate.commands.launch',
           '--config_file', str(P.ROOT/'configs/accelerate/gazewam.yaml'),
           '--num_processes', str(count), '--num_machines', '1', '--machine_rank', '0',
           '--mixed_precision', 'bf16', '--num_cpu_threads_per_process', '8',
           '--main_process_port', str(port)]
    if count > 1: cmd.append('--multi_gpu')
    cmd += ['--module', 'training.vpp2_adapt.run_distributed', '--expected-world-size', str(count), *arguments]
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog='Remaining arguments are forwarded to run_distributed.')
    p.add_argument('--gpus', default='0', help='Indices within inherited CUDA_VISIBLE_DEVICES, or physical indices if unset')
    p.add_argument('--port', type=int, default=0, help='0 selects a free local rendezvous port')
    p.add_argument('--dry-run', action='store_true')
    args, rest = p.parse_known_args()
    if int(os.environ.get('WORLD_SIZE', '1')) > 1: p.error('Do not nest distributed launchers')
    try: visible = resolve_gpus(args.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
    except ValueError as error: p.error(str(error))
    port = args.port
    if port == 0:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    cmd = command(args.gpus, port, rest)
    print('CUDA_VISIBLE_DEVICES=' + visible + ' ' + shlex.join(cmd), flush=True)
    if args.dry_run: return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible, PYTHONUNBUFFERED='1')
    if not env.get('PYTORCH_ALLOC_CONF') and not env.get('PYTORCH_CUDA_ALLOC_CONF'):
        env['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    os.execve(str(P.POLICY_PYTHON), cmd, env)


if __name__ == '__main__': main()
