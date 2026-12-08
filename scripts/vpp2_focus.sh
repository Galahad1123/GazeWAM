#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GAZEWAM_ROOT="$TASK_ROOT"
config="${GAZEWAM_PATHS_FILE:-${TASK_ROOT}/configs/paths.env}"
if [[ -f "$config" ]]; then source "$config"; fi
workspace="${GAZEWAM_WORKSPACE:-${TASK_ROOT}/workspace}"
exec "$TASK_ROOT/scripts/gazewam" policy -m training.vpp2_focus.run \
 --vpp2-repo "${VPP2_REPO:-${TASK_ROOT}/third_party/vpp2}" \
 --weights "${VPP2_WEIGHTS:-${workspace}/models/VPP2/checkpoints}" \
 --dataset "${FOCUS_DATASET:-${workspace}/datasets/libero10_focus_v2}" "$@"
