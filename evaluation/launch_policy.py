"""Launch each adapter inside its own environment with pinned local assets."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT.parent/'models'
POLICIES = {
    'pi05': ('openpi', 'pi05_adapter:Policy', 'pi05_libero'),
    'fastwam': ('FastWAM', 'fastwam_adapter:Policy', 'fastwam/libero_uncond_2cam224.pt'),
    'vpp2': ('video-prediction-policy-2', 'vpp2_adapter:Policy', 'VPP2/checkpoints/libero/action_step030000.pt'),
    'openwam': ('OpenWAM', 'openwam_adapter:Policy', 'OpenWAM-VTA-LIBERO10/model_state.pt'),
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=POLICIES)
    p.add_argument('--port', type=int, default=8100)
    p.add_argument('--wrist-mode', choices=['black', 'mask', 'full'], default='black')
    p.add_argument('--smoke-output', type=Path, help='Run inference and two client-server planning chunks, then exit')
    args = p.parse_args()
    repo, adapter, checkpoint = POLICIES[args.model]
    if args.wrist_mode == 'mask':
        if args.model != 'pi05':
            p.error('Native view mask is only configured for pi05')
        adapter = 'pi05_adapter:MaskPolicy'
    python = str(ROOT/repo/'.venv/bin/python')
    os.environ['GAZEWAM_WRIST_MODE'] = args.wrist_mode
    os.environ.update(HF_HUB_OFFLINE='1', DIFFSYNTH_SKIP_DOWNLOAD='true', PYTHONUNBUFFERED='1',
                      OPENPI_DATA_HOME=str(MODELS/'openpi-cache'), XLA_PYTHON_CLIENT_PREALLOCATE='false')
    base = Path(__file__).parent
    if args.smoke_output:
        cmd = [python, str(base/'smoke_policy.py'), '--adapter', adapter, '--checkpoint', str(MODELS/checkpoint),
               '--output', str(args.smoke_output.resolve()), '--closed-loop']
    else:
        cmd = [python, str(base/'server.py'), '--adapter', adapter, '--checkpoint', str(MODELS/checkpoint), '--port', str(args.port)]
    os.execv(python, cmd)

if __name__ == '__main__':
    main()
