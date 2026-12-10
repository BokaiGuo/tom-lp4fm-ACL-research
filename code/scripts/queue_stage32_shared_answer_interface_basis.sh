#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
REPLICATION_LABEL="${REPLICATION_LABEL:-qwen25_7b_shared_answer_basis}"
BASIS_RANK="${BASIS_RANK:-3}"
PLAN="${PLAN:-results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage32_shared_answer_interface_basis_plan.csv}"
STIMULI_JSONL="${STIMULI_JSONL:-runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl}"
RUN_DIR="${RUN_DIR:-runs/stage32_shared_answer_interface_basis_qwen25_7b_20260711}"
MAX_USED_MIB="${MAX_USED_MIB:-600}"
POLL_SECONDS="${POLL_SECONDS:-120}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
ALLOW_MODEL_DOWNLOAD="${ALLOW_MODEL_DOWNLOAD:-0}"

mkdir -p "$RUN_DIR"

echo "stage32 shared answer-interface basis queue started at $(date -Is)"
echo "plan=$PLAN"
echo "stimuli_jsonl=$STIMULI_JSONL"
echo "run_dir=$RUN_DIR"
echo "model=$MODEL"
echo "replication_label=$REPLICATION_LABEL"
echo "basis_rank=$BASIS_RANK"
echo "max_used_mib=$MAX_USED_MIB poll_seconds=$POLL_SECONDS"

python scripts/build_stage32_shared_answer_interface_basis_plan.py \
  --reference-model "$MODEL" \
  --replication-label "$REPLICATION_LABEL" \
  --basis-rank "$BASIS_RANK"

MODEL_CACHE_ROOT="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
MODEL_CACHE_DIR="$MODEL_CACHE_ROOT/models--${MODEL//\//--}"
if [ "$ALLOW_MODEL_DOWNLOAD" != "1" ] && [ ! -d "$MODEL_CACHE_DIR" ]; then
  {
    echo "# Stage-32 Queue Blocked"
    echo
    echo "- Time: $(date -Is)"
    echo "- Model: \`$MODEL\`"
    echo "- Expected cache dir: \`$MODEL_CACHE_DIR\`"
    echo "- Reason: model artifact is not present locally and ALLOW_MODEL_DOWNLOAD is not set."
    echo "- Action: download or mount the model, then rerun this queue."
  } > "$RUN_DIR/stage32_model_artifact_blocked.md"
  echo "model artifact missing: $MODEL_CACHE_DIR" >&2
  python scripts/build_stage32_shared_answer_interface_basis_audit.py \
    --fit-csv "$RUN_DIR/stage32_shared_basis_fit.csv" \
    --effects-csv "$RUN_DIR/stage32_shared_answer_interface_effects.csv" \
    --basis-summary "$RUN_DIR/stage32_shared_basis_summary.json" \
    --reference-model "$MODEL" \
    --replication-label "$REPLICATION_LABEL"
  exit 2
fi

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not available; cannot run real Stage-32 shared-basis evaluation" >&2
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

python scripts/run_stage32_shared_answer_interface_basis.py \
  --plan "$PLAN" \
  --stimuli-jsonl "$STIMULI_JSONL" \
  --model "$MODEL" \
  --output-dir "$RUN_DIR" \
  --basis-rank "$BASIS_RANK" \
  --refresh-token-positions \
  --progress-every "$PROGRESS_EVERY" \
  --checkpoint-every "$CHECKPOINT_EVERY" \
  --resume-from-checkpoint

python scripts/build_stage32_shared_answer_interface_basis_audit.py \
  --fit-csv "$RUN_DIR/stage32_shared_basis_fit.csv" \
  --effects-csv "$RUN_DIR/stage32_shared_answer_interface_effects.csv" \
  --basis-summary "$RUN_DIR/stage32_shared_basis_summary.json" \
  --reference-model "$MODEL" \
  --replication-label "$REPLICATION_LABEL"

echo "stage32 shared answer-interface basis queue finished at $(date -Is)"
