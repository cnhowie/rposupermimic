#!/usr/bin/env bash
# Safe V6 30k capsule training launcher (non-destructive; no deletion commands).
# Fresh:  bash scripts/run_v6_capsule_30k.sh
# Resume: bash scripts/run_v6_capsule_30k.sh --resume [checkpoint last.pt]
set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR="logs/rpo_stage2_v6_capsule_30k"
MANIFEST="data/rpo_stage2_v6_train/manifest_v6.json"
EXPECTED_MANIFEST="53276aad7f93b842e8cf77c3718a3ca94c226e3ec6e4f0b1d1e3bb552a010860"
RESUME_PATH=""

if [ "${1:-}" = "--resume" ]; then
  if [ "$#" -gt 2 ]; then
    echo "usage: bash scripts/run_v6_capsule_30k.sh [--resume [last.pt]]" >&2
    exit 2
  fi
  RESUME_PATH="${2:-$LOG_DIR/last.pt}"
elif [ "$#" -gt 0 ]; then
  echo "usage: bash scripts/run_v6_capsule_30k.sh [--resume [last.pt]]" >&2
  exit 2
fi

# Re-entry guard: an existing run directory is only resumed explicitly.
if [ -e "$LOG_DIR" ] && [ -z "$RESUME_PATH" ]; then
  echo "refusing fresh start: log directory already exists: $LOG_DIR (pass --resume to continue)" >&2
  exit 1
fi

if [ ! -f "$MANIFEST" ]; then
  echo "frozen V6 manifest missing: $MANIFEST" >&2
  exit 1
fi
ACTUAL_MANIFEST="$(sha256sum "$MANIFEST" | awk '{print $1}')"
if [ "$ACTUAL_MANIFEST" != "$EXPECTED_MANIFEST" ]; then
  echo "frozen V6 manifest sha256 mismatch: got $ACTUAL_MANIFEST expected $EXPECTED_MANIFEST" >&2
  exit 1
fi

if [ -n "$RESUME_PATH" ]; then
  if [ ! -f "$RESUME_PATH" ]; then
    echo "resume checkpoint not found: $RESUME_PATH" >&2
    exit 1
  fi
fi

mkdir -p "$LOG_DIR"
export PYTHONPATH=src
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export PM_SMOKE_TELEMETRY="$LOG_DIR/telemetry.jsonl"

COMMON=(
  --robot rpo --motion_dir data/rpo_stage2_v6_train --seed 0
  --iterations 30000 --ckpt_every 6000 --log_every 1
  --num_envs 2048 --buffer_steps 500 --warmup_steps 750 --horizon 16
  --wrist_kernel 0 --wrist_ori_kernel 0 --wrist_payload 0
  --rate_ref 1.0 --foot_stance 0.25 --contact_floor --dr_solref 0.008,0.015
  --reset_alloc lp --start_alloc lp --cover_clusters 24 --cover_m 8
  --wm_batches 4 --wm_batch 512 --pi_batch 512
  --rpo_xml rpo_capsule_v1.xml --log_dir "$LOG_DIR"
)
EXTRA=()
if [ -n "$RESUME_PATH" ]; then
  EXTRA+=(--resume "$RESUME_PATH")
  echo "v6_capsule_30k: RESUMING from $RESUME_PATH" | tee -a "$LOG_DIR/stdout.log"
else
  echo "v6_capsule_30k: FRESH zero-init run (log_dir=$LOG_DIR)" | tee -a "$LOG_DIR/stdout.log"
fi

.venv/bin/python -u -m partymimic.train "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$LOG_DIR/stdout.log"
