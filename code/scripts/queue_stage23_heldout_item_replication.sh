#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PLAN="${PLAN:-results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage23_heldout_item_replication_plan.csv}"
STIMULI_JSONL="${STIMULI_JSONL:-runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl}"
RUN_DIR="${RUN_DIR:-runs/stage23_heldout_items_qwen25_7b_20260710}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
REPLICATION_LABEL="${REPLICATION_LABEL:-qwen25_7b_probe_train_items}"
HELDOUT_SPLIT="${HELDOUT_SPLIT:-probe_train}"
MAX_USED_MIB="${MAX_USED_MIB:-600}"
POLL_SECONDS="${POLL_SECONDS:-120}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"

mkdir -p "$RUN_DIR"

echo "stage23 held-out item replication queue started at $(date -Is)"
echo "plan=$PLAN"
echo "stimuli_jsonl=$STIMULI_JSONL"
echo "run_dir=$RUN_DIR"
echo "model=$MODEL"
echo "replication_label=$REPLICATION_LABEL"
echo "max_used_mib=$MAX_USED_MIB poll_seconds=$POLL_SECONDS"

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not available; cannot run real Stage-23 replication" >&2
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

python scripts/run_stage20_readout_subspace_interventions.py \
  --plan "$PLAN" \
  --stimuli-jsonl "$STIMULI_JSONL" \
  --model "$MODEL" \
  --output-dir "$RUN_DIR" \
  --refresh-token-positions \
  --progress-every "$PROGRESS_EVERY" \
  --checkpoint-every "$CHECKPOINT_EVERY" \
  --resume-from-checkpoint

python scripts/build_stage23_heldout_item_replication_audit.py \
  --run-dirs "$RUN_DIR" \
  --reference-model "$MODEL" \
  --heldout-split "$HELDOUT_SPLIT" \
  --replication-label "$REPLICATION_LABEL"

python scripts/build_oral_submission_gate.py

echo "stage23 held-out item replication queue finished at $(date -Is)"
