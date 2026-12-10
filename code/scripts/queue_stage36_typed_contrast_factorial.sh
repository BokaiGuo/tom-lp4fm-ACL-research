#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="${STAMP:-20260730}"
RESEARCH_DATE="${RESEARCH_DATE:-2026-07-30}"
MAX_USED_MIB="${MAX_USED_MIB:-500}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_MEMORY="${MAX_MEMORY:-0=12GiB,cpu=48GiB}"
DTYPE="${DTYPE:-float16}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"

INSTRUCT_MODEL="Qwen/Qwen2.5-7B-Instruct"
BASE_MODEL="Qwen/Qwen2.5-7B"
MIRROR="${MIRROR:-https://hf-mirror.com}"
STIMULI="runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl"
I2B_DELTA="runs/stage35_factorial_checkpoint_transport_20260729/artifacts/qwen25_7b_instruct_factorial.pt"
B2I_DELTA="runs/stage35_factorial_checkpoint_transport_20260729/artifacts/qwen25_7b_base_factorial.pt"

ROOT="runs/stage36_typed_contrast_factorial_${STAMP}"
RESULT_ROOT="results/oral_readiness_pack_20260707/stage36_typed_contrast_factorial_${STAMP}"
I2B_PLAN="$RESULT_ROOT/instruct_to_base/stage36_typed_contrast_factorial_plan.csv"
B2I_PLAN="$RESULT_ROOT/base_to_instruct/stage36_typed_contrast_factorial_plan.csv"
I2B_CONTRAST="$ROOT/artifacts/qwen25_7b_instruct_contrasts.pt"
B2I_CONTRAST="$ROOT/artifacts/qwen25_7b_base_contrasts.pt"
I2B_RUN="$ROOT/real_instruct_to_base"
B2I_RUN="$ROOT/real_base_to_instruct"
MODEL_SLOT="$ROOT/model_slot"
STATUS="$RESULT_ROOT/stage36_queue_status.md"

mkdir -p "$ROOT/artifacts" "$ROOT/offload" "$MODEL_SLOT" "$RESULT_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

write_status() {
  local phase="$1"
  local detail="$2"
  {
    echo "# Stage-36 Queue Status"
    echo
    echo "- Research date: $RESEARCH_DATE"
    echo "- Host runtime clock: $(date -Is) (operational timestamp only)"
    echo "- Phase: \`$phase\`"
    echo "- Detail: $detail"
    echo "- Instruct -> Base run: \`$I2B_RUN\`"
    echo "- Base -> Instruct run: \`$B2I_RUN\`"
  } > "$STATUS"
}

wait_for_gpu() {
  while true; do
    local used_mib
    used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    if [[ "$used_mib" =~ ^[0-9]+$ ]] && [ "$used_mib" -le "$MAX_USED_MIB" ]; then
      return
    fi
    write_status "waiting_for_gpu" "GPU memory used=${used_mib}MiB; threshold=${MAX_USED_MIB}MiB."
    sleep "$POLL_SECONDS"
  done
}

model_args=(--device-map auto --dtype "$DTYPE" --max-memory "$MAX_MEMORY")
if [ "$LOAD_IN_4BIT" = "1" ]; then
  model_args+=(--load-in-4bit)
fi

download_model() {
  local model="$1"
  local model_slug="models--${model//\//--}"
  write_status "downloading_model" "Downloading $model into the resumable single-model slot."
  HF_HOME="$MODEL_SLOT/hf" python scripts/download_hf_mirror_snapshot.py --model "$model" --mirror "$MIRROR" >&2
  local commit
  commit="$(cat "$MODEL_SLOT/hf/hub/$model_slug/refs/main")"
  local snapshot="$MODEL_SLOT/hf/hub/$model_slug/snapshots/$commit"
  test -s "$snapshot/config.json"
  test -s "$snapshot/model.safetensors.index.json"
  printf '%s\n' "$snapshot"
}

clear_model_slot() {
  rm -rf "$MODEL_SLOT/hf"
  mkdir -p "$MODEL_SLOT"
}

run_local_model() {
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$@"
}

test -s "$I2B_PLAN"
test -s "$B2I_PLAN"
test -s "$I2B_DELTA"
test -s "$B2I_DELTA"

instruct_snapshot=""
if [ ! -s "$I2B_CONTRAST" ]; then
  instruct_snapshot="$(download_model "$INSTRUCT_MODEL")"
  wait_for_gpu
  write_status "exporting_instruct_contrasts" "Exporting source-checkpoint one-vs-rest target/wrong contrast directions."
  run_local_model python scripts/export_stage36_typed_contrast_directions.py \
    --plan "$I2B_PLAN" --stimuli-jsonl "$STIMULI" --model "$instruct_snapshot" \
    --output "$I2B_CONTRAST" "${model_args[@]}" \
    --offload-folder "$ROOT/offload/export_instruct" --progress-every "$PROGRESS_EVERY"
fi
clear_model_slot

base_snapshot=""
if [ ! -s "$I2B_RUN/stage36_typed_contrast_effects.csv" ] || [ ! -s "$B2I_CONTRAST" ]; then
  base_snapshot="$(download_model "$BASE_MODEL")"
fi
if [ ! -s "$I2B_RUN/stage36_typed_contrast_effects.csv" ]; then
  wait_for_gpu
  write_status "running_instruct_to_base" "Running 1200 real same-delta typed-contrast rows on Qwen2.5-7B Base."
  run_local_model python scripts/run_stage36_typed_contrast_factorial.py \
    --plan "$I2B_PLAN" --stimuli-jsonl "$STIMULI" \
    --delta-artifact "$I2B_DELTA" --contrast-artifact "$I2B_CONTRAST" \
    --model "$base_snapshot" --output-dir "$I2B_RUN" "${model_args[@]}" \
    --offload-folder "$ROOT/offload/i2b" --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" --resume-from-checkpoint
fi
if [ ! -s "$B2I_CONTRAST" ]; then
  wait_for_gpu
  write_status "exporting_base_contrasts" "Exporting reverse source-checkpoint one-vs-rest target/wrong contrast directions."
  run_local_model python scripts/export_stage36_typed_contrast_directions.py \
    --plan "$B2I_PLAN" --stimuli-jsonl "$STIMULI" --model "$base_snapshot" \
    --output "$B2I_CONTRAST" "${model_args[@]}" \
    --offload-folder "$ROOT/offload/export_base" --progress-every "$PROGRESS_EVERY"
fi
clear_model_slot

if [ ! -s "$B2I_RUN/stage36_typed_contrast_effects.csv" ]; then
  instruct_snapshot="$(download_model "$INSTRUCT_MODEL")"
  wait_for_gpu
  write_status "running_base_to_instruct" "Running 1200 real reverse same-delta typed-contrast rows on Qwen2.5-7B-Instruct."
  run_local_model python scripts/run_stage36_typed_contrast_factorial.py \
    --plan "$B2I_PLAN" --stimuli-jsonl "$STIMULI" \
    --delta-artifact "$B2I_DELTA" --contrast-artifact "$B2I_CONTRAST" \
    --model "$instruct_snapshot" --output-dir "$B2I_RUN" "${model_args[@]}" \
    --offload-folder "$ROOT/offload/b2i" --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" --resume-from-checkpoint
  clear_model_slot
fi

write_status "building_combined_audit" "Both directions completed; auditing same-delta specificity, dose response, and factorial effects."
python scripts/build_stage36_typed_contrast_factorial_audit.py \
  --run-dirs "$I2B_RUN" "$B2I_RUN" --output-dir "$RESULT_ROOT/combined_audit"
write_status "complete" "Stage-36 real bidirectional typed-contrast factorial and audit completed."
echo "Stage-36 queue completed at $(date -Is)"
