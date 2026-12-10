#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PLAN="${PLAN:-results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage19_readout_layer_sweep_plan.csv}"
RUN_DIR="${RUN_DIR:-runs/stage19_readout_layer_sweep_full_20260710}"
MAX_USED_MIB="${MAX_USED_MIB:-1200}"
POLL_SECONDS="${POLL_SECONDS:-120}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"

mkdir -p "$RUN_DIR"

echo "stage19 queue started at $(date -Is)"
echo "plan=$PLAN"
echo "run_dir=$RUN_DIR"
echo "max_used_mib=$MAX_USED_MIB poll_seconds=$POLL_SECONDS"

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not available; cannot run real Stage-19 sweep" >&2
    exit 1
  fi
  used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  echo "gpu memory used=${used_mib}MiB total=${total_mib}MiB at $(date -Is)"
  if [[ "$used_mib" =~ ^[0-9]+$ ]] && [ "$used_mib" -le "$MAX_USED_MIB" ]; then
    break
  fi
  sleep "$POLL_SECONDS"
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python scripts/run_stage14_flip_budget_interventions.py \
  --execution-plan "$PLAN" \
  --output-dir "$RUN_DIR" \
  --progress-every "$PROGRESS_EVERY" \
  --checkpoint-every "$CHECKPOINT_EVERY" \
  --resume-from-checkpoint

python scripts/build_stage19_readout_layer_sweep_audit.py \
  --run-dirs "$RUN_DIR"

python scripts/build_oral_submission_gate.py

echo "stage19 queue finished at $(date -Is)"
