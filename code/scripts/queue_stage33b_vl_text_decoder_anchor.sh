#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
ANCHOR_LABEL="${ANCHOR_LABEL:-qwen25_vl_7b_text_decoder}"
ANCHOR_ROLE="${ANCHOR_ROLE:-second_high_capacity_qwen25_vl_text_decoder_anchor}"
PLAN_DIR="${PLAN_DIR:-results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage33b_vl_text_decoder_anchor}"
PLAN="${PLAN:-$PLAN_DIR/stage33_high_capacity_anchor_plan.csv}"
STIMULI_JSONL="${STIMULI_JSONL:-runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl}"
RUN_DIR="${RUN_DIR:-runs/stage33b_vl_text_decoder_anchor_qwen25_vl_7b_20260711}"
MAX_USED_MIB="${MAX_USED_MIB:-3500}"
POLL_SECONDS="${POLL_SECONDS:-120}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
WAIT_FOR_MAIN_STAGE33="${WAIT_FOR_MAIN_STAGE33:-1}"

mkdir -p "$RUN_DIR"

echo "stage33b VL text-decoder fallback queue started at $(date -Is)"
echo "plan=$PLAN"
echo "stimuli_jsonl=$STIMULI_JSONL"
echo "run_dir=$RUN_DIR"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "wait_for_main_stage33=$WAIT_FOR_MAIN_STAGE33"
echo "max_used_mib=$MAX_USED_MIB poll_seconds=$POLL_SECONDS"

python scripts/build_stage33_high_capacity_anchor_plan.py \
  --anchor-model "$MODEL" \
  --anchor-label "$ANCHOR_LABEL" \
  --anchor-role "$ANCHOR_ROLE" \
  --output-dir "$PLAN_DIR"

if [ "$WAIT_FOR_MAIN_STAGE33" = "1" ]; then
  while pgrep -f "stage33_high_capacity_anchor_deepseek_r1_distill_qwen_7b" >/dev/null 2>&1; do
    echo "main Stage-33 DeepSeek queue still active at $(date -Is); waiting before VL fallback"
    sleep "$POLL_SECONDS"
  done
fi

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not available; cannot run real Stage-33b VL fallback" >&2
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

export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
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

python scripts/build_stage33_high_capacity_anchor_audit.py \
  --run-dirs "$RUN_DIR" \
  --anchor-model "$MODEL" \
  --anchor-label "$ANCHOR_LABEL" \
  --output-dir "$PLAN_DIR"

echo "stage33b VL text-decoder fallback queue finished at $(date -Is)"
