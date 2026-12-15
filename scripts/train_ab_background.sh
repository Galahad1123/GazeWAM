#!/usr/bin/env bash
# Two independent single-GPU experiments, detached from the calling terminal.
set -euo pipefail

dry_run=0
case "${1:-}" in
  --dry-run) dry_run=1; shift ;;
  -h|--help)
    echo "Usage: bash scripts/train_ab_background.sh [--dry-run]"
    echo "CUDA 12.8; A/B on visible GPUs 0/1; micro/global batch 16; 2000 steps."
    echo "Starts detached jobs and returns immediately; logs/PIDs/exit codes stay under lizk/results/gazewam."
    exit 0 ;;
esac
if (( $# )); then echo "Unknown argument: $1" >&2; exit 2; fi

export GAZEWAM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GAZEWAM_PATHS_FILE="$GAZEWAM_ROOT/configs/paths.cu128.env"
source "$GAZEWAM_PATHS_FILE"
cd "$GAZEWAM_ROOT"
[[ -x "$POLICY_PYTHON" ]] || { echo "Missing cu128 interpreter: $POLICY_PYTHON" >&2; exit 1; }
for tool in nohup setsid; do command -v "$tool" >/dev/null; done

train_root="$GAZEWAM_RESULTS/train_AB_$(date -u +%Y%m%dT%H%M%S_%NZ)_$$"
common=(--micro 16 --global-batch 16 --steps 2000 --lr 1e-4
        --warmup 100 --schedule-steps 2000 --save-every 100 --resume-every 100)

if (( ! dry_run )); then
  # Respect inherited CUDA_VISIBLE_DEVICES, exactly as the training launcher does.
  "$POLICY_PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise SystemExit('A/B background training requires at least two visible CUDA GPUs.')
for i in (0, 1):
    p = torch.cuda.get_device_properties(i)
    print(f'Visible GPU {i}: {p.name}, {p.total_memory / 2**30:.2f} GiB', flush=True)
PY
  mkdir -p "$GAZEWAM_RESULTS"
  mkdir "$train_root"
fi

for variant in A B; do
  gpu=0
  [[ "$variant" == B ]] && gpu=1
  cmd=(bash "$GAZEWAM_ROOT/scripts/train_distributed.sh" --gpus "$gpu"
       --variant "$variant" "${common[@]}" --output "$train_root/$variant")
  if (( dry_run )); then
    "${cmd[@]}" --dry-run
    continue
  fi
  # Logs live outside A/ and B/: the trainer requires empty output directories.
  printf '%q ' "${cmd[@]}" > "$train_root/$variant.command.sh"
  printf '\n' >> "$train_root/$variant.command.sh"
  nohup setsid bash -c '
    status_file=$1
    shift
    "$@"
    code=$?
    printf "%s\n" "$code" > "$status_file"
    exit "$code"
  ' gazewam-background "$train_root/$variant.exitcode" "${cmd[@]}" \
    > "$train_root/$variant.log" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$train_root/$variant.pid"
  echo "$variant submitted in background: supervisor PID=$pid, visible GPU=$gpu"
done

if (( dry_run )); then
  echo "Dry run complete: no training started or output directory created."
else
  echo "Results: $train_root"
  printf 'Follow logs: tail -n 30 -F %q %q\n' "$train_root/A.log" "$train_root/B.log"
  echo "Submission is not a training-success check; inspect the logs and trainer status.json."
  echo "A.exitcode/B.exitcode appear when jobs exit (0=success)."
fi
