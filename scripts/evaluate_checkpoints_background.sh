#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$root/scripts/gazewam-cu128" policy -m training.vpp2_adapt.evaluate_checkpoints "$@"
