#!/usr/bin/env bash
# B GazeWAM: eight H200 GPUs; detached Video/ROI -> Action pipeline, resumable.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$root/scripts/gazewam-cu128" policy -m training.staged_jobs B "$@"
