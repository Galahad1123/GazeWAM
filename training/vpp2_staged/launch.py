"""Single-node Accelerate launcher for the independent staged trainer."""
import argparse
import os
import shlex
import socket

from gazewam import paths as P
from training.vpp2_adapt.launch_distributed import resolve_gpus


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true')
    args, rest = parser.parse_known_args()
    if '--' in rest:
        parser.error('Pass --gpus 0,1 directly, without a separate -- token')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        parser.error('Do not nest distributed launchers')
    try:
        visible = resolve_gpus(args.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
    except ValueError as error:
        parser.error(str(error))
    count = len(args.gpus.split(','))
    port = args.port
    if not 0 <= port <= 65535:
        parser.error('port must be in 0..65535')
    if not port:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    if '-h' in rest or '--help' in rest:
        from .run import parser as training_parser
        training_parser().print_help()
        print('\nLauncher: --gpus 0 or --gpus 0,1; --port 0; --dry-run')
        return
    command = [str(P.POLICY_PYTHON), '-m', 'accelerate.commands.launch',
               '--config_file', str(P.ROOT / 'configs/accelerate/gazewam.yaml'),
               '--num_processes', str(count), '--num_machines', '1', '--machine_rank', '0',
               '--mixed_precision', 'bf16', '--num_cpu_threads_per_process', '8',
               '--main_process_port', str(port)]
    if count > 1:
        command.append('--multi_gpu')
    command += ['--module', 'training.vpp2_staged.run', '--expected-world-size', str(count), *rest]
    print('CUDA_VISIBLE_DEVICES=' + visible + ' ' + shlex.join(command), flush=True)
    if not args.dry_run:
        os.execve(str(P.POLICY_PYTHON), command,
                  dict(os.environ, CUDA_VISIBLE_DEVICES=visible, PYTHONUNBUFFERED='1'))


if __name__ == '__main__':
    main()
