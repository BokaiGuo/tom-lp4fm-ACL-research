#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
ANCHOR_LABEL="${ANCHOR_LABEL:-deepseek_r1_distill_qwen_7b}"
PLAN="${PLAN:-results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage33_high_capacity_anchor_plan.csv}"
STIMULI_JSONL="${STIMULI_JSONL:-runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl}"
RUN_DIR="${RUN_DIR:-runs/stage33_high_capacity_anchor_deepseek_r1_distill_qwen_7b_20260711}"
MAX_USED_MIB="${MAX_USED_MIB:-3500}"
POLL_SECONDS="${POLL_SECONDS:-120}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
ALLOW_MODEL_DOWNLOAD="${ALLOW_MODEL_DOWNLOAD:-0}"
PREFETCH_MODEL="${PREFETCH_MODEL:-1}"
DEVICE_MAP="${DEVICE_MAP:-single}"
DTYPE="${DTYPE:-float16}"
MAX_MEMORY="${MAX_MEMORY:-}"
OFFLOAD_FOLDER="${OFFLOAD_FOLDER:-}"
LOAD_IN_8BIT="${LOAD_IN_8BIT:-0}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"

mkdir -p "$RUN_DIR"

echo "stage33 high-capacity anchor queue started at $(date -Is)"
echo "plan=$PLAN"
echo "stimuli_jsonl=$STIMULI_JSONL"
echo "run_dir=$RUN_DIR"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "max_used_mib=$MAX_USED_MIB poll_seconds=$POLL_SECONDS"
echo "prefetch_model=$PREFETCH_MODEL allow_model_download=$ALLOW_MODEL_DOWNLOAD"
echo "device_map=$DEVICE_MAP dtype=$DTYPE max_memory=${MAX_MEMORY:-<unset>} offload_folder=${OFFLOAD_FOLDER:-<unset>} load_in_8bit=$LOAD_IN_8BIT load_in_4bit=$LOAD_IN_4BIT"
echo "hf_hub_disable_xet=$HF_HUB_DISABLE_XET hf_hub_enable_hf_transfer=$HF_HUB_ENABLE_HF_TRANSFER download_timeout=$HF_HUB_DOWNLOAD_TIMEOUT etag_timeout=$HF_HUB_ETAG_TIMEOUT"

python scripts/build_stage33_high_capacity_anchor_plan.py \
  --anchor-model "$MODEL" \
  --anchor-label "$ANCHOR_LABEL"

run_anchor_preflight() {
  local preflight_dir="$1"
  set +e
  python scripts/build_second_text_anchor_preflight.py \
    --models "$MODEL" \
    --reference-model "Qwen/Qwen2.5-7B-Instruct" \
    --output-dir "$preflight_dir"
  local rc=$?
  set -e
  return "$rc"
}

write_anchor_blocked() {
  local reason="$1"
  {
    echo "# Stage-33 Queue Blocked"
    echo
    echo "- Time: $(date -Is)"
    echo "- Model: \`$MODEL\`"
    echo "- Anchor label: \`$ANCHOR_LABEL\`"
    echo "- Reason: $reason"
    echo "- Action: complete or mount a second text-only high-capacity model artifact, then rerun this queue."
    echo "- Preflight: \`$RUN_DIR/second_text_anchor_preflight\`"
  } > "$RUN_DIR/stage33_model_artifact_blocked.md"
  echo "model artifact blocked: $reason" >&2
  python scripts/build_stage33_high_capacity_anchor_audit.py \
    --run-dirs "$RUN_DIR" \
    --anchor-model "$MODEL" \
    --anchor-label "$ANCHOR_LABEL" || true
  exit 2
}

if ! run_anchor_preflight "$RUN_DIR/second_text_anchor_preflight"; then
  if [ "$ALLOW_MODEL_DOWNLOAD" != "1" ]; then
    write_anchor_blocked "local preflight found no complete runnable second text-only high-capacity anchor and ALLOW_MODEL_DOWNLOAD is not set."
  fi
  if [ "$PREFETCH_MODEL" != "1" ]; then
    write_anchor_blocked "local preflight found no complete runnable anchor and PREFETCH_MODEL is disabled."
  fi
fi

export HF_HUB_DISABLE_XET
export HF_HUB_ENABLE_HF_TRANSFER
export HF_HUB_DOWNLOAD_TIMEOUT
export HF_HUB_ETAG_TIMEOUT

if [ "$PREFETCH_MODEL" = "1" ]; then
  set +e
  python - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download

model = sys.argv[1]
snapshot_download(
    model,
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "model.safetensors.index.json",
        "*.safetensors",
    ],
)
PY
  prefetch_rc=$?
  set -e
  if [ "$prefetch_rc" -ne 0 ]; then
    run_anchor_preflight "$RUN_DIR/second_text_anchor_preflight" || true
    write_anchor_blocked "snapshot_download failed with exit code $prefetch_rc; see stage33 queue log and preflight files."
  fi
  if ! run_anchor_preflight "$RUN_DIR/second_text_anchor_preflight"; then
    write_anchor_blocked "snapshot_download finished but preflight still found incomplete or unsuitable model artifacts."
  fi
fi

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not available; cannot run real Stage-33 high-capacity anchor" >&2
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

stage20_model_args=(
  --device-map "$DEVICE_MAP"
  --dtype "$DTYPE"
)
if [ -n "$MAX_MEMORY" ]; then
  stage20_model_args+=(--max-memory "$MAX_MEMORY")
fi
if [ -n "$OFFLOAD_FOLDER" ]; then
  mkdir -p "$OFFLOAD_FOLDER"
  stage20_model_args+=(--offload-folder "$OFFLOAD_FOLDER")
fi
if [ "$LOAD_IN_8BIT" = "1" ]; then
  stage20_model_args+=(--load-in-8bit)
fi
if [ "$LOAD_IN_4BIT" = "1" ]; then
  stage20_model_args+=(--load-in-4bit)
fi

python scripts/run_stage20_readout_subspace_interventions.py \
  --plan "$PLAN" \
  --stimuli-jsonl "$STIMULI_JSONL" \
  --model "$MODEL" \
  --output-dir "$RUN_DIR" \
  "${stage20_model_args[@]}" \
  --refresh-token-positions \
  --progress-every "$PROGRESS_EVERY" \
  --checkpoint-every "$CHECKPOINT_EVERY" \
  --resume-from-checkpoint

python scripts/build_stage33_high_capacity_anchor_audit.py \
  --run-dirs "$RUN_DIR" \
  --anchor-model "$MODEL" \
  --anchor-label "$ANCHOR_LABEL"

python scripts/build_stage33_high_capacity_anchor_audit.py \
  --run-dirs "$RUN_DIR" \
  --anchor-model "$MODEL" \
  --anchor-label "$ANCHOR_LABEL" \
  --output-dir "$RUN_DIR/audit"

echo "stage33 high-capacity anchor queue finished at $(date -Is)"
