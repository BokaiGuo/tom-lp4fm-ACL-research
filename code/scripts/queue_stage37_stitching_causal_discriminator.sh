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
MIRROR="${MIRROR:-https://hf-mirror.com}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"

BASE_MODEL="Qwen/Qwen2.5-7B"
INSTRUCT_MODEL="Qwen/Qwen2.5-7B-Instruct"
STIMULI="runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl"
STAGE36_RESULT="results/oral_readiness_pack_20260707/stage36_typed_contrast_factorial_${STAMP}"
STAGE36_ROOT="runs/stage36_typed_contrast_factorial_${STAMP}"
STAGE36_DECISION="$STAGE36_RESULT/combined_audit/stage36_typed_contrast_factorial_decision.json"
THEORY_ROOT="results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_${STAMP}"
STITCH_ROOT="$THEORY_ROOT/stitching"
RUN_ROOT="runs/stage37_stitching_causal_discriminator_${STAMP}"
MODEL_SLOT="$RUN_ROOT/model_slot"
STATUS="$THEORY_ROOT/stage37_stitching_queue_status.md"

B2I_PLAN="$STITCH_ROOT/stage37_base_to_instruct_heldout_causal_plan.csv"
I2B_PLAN="$STITCH_ROOT/stage37_instruct_to_base_heldout_causal_plan.csv"
B2I_CONTRAST="$STAGE36_ROOT/artifacts/qwen25_7b_base_contrasts.pt"
I2B_CONTRAST="$STAGE36_ROOT/artifacts/qwen25_7b_instruct_contrasts.pt"
B2I_ALIGNED="$STITCH_ROOT/stage37_base_to_instruct_aligned_deltas.pt"
B2I_SHUFFLED="$STITCH_ROOT/stage37_base_to_instruct_shuffled_deltas.pt"
I2B_ALIGNED="$STITCH_ROOT/stage37_instruct_to_base_aligned_deltas.pt"
I2B_SHUFFLED="$STITCH_ROOT/stage37_instruct_to_base_shuffled_deltas.pt"

mkdir -p "$RUN_ROOT" "$MODEL_SLOT" "$THEORY_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

write_status() {
  local phase="$1"
  local detail="$2"
  {
    echo "# Stage-37 Stitching Queue Status"
    echo
    echo "- Research date: $RESEARCH_DATE"
    echo "- Host runtime clock: $(date -Is) (operational timestamp only)"
    echo "- Phase: \`$phase\`"
    echo "- Detail: $detail"
    echo "- Stage-36 prerequisite: \`$STAGE36_DECISION\`"
  } > "$STATUS"
}

wait_for_stage36() {
  while [ ! -s "$STAGE36_DECISION" ]; do
    write_status "waiting_for_stage36" "Waiting for the real typed-contrast audit before causal stitching comparison."
    sleep "$POLL_SECONDS"
  done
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

download_model() {
  local model="$1"
  local model_slug="models--${model//\//--}"
  write_status "downloading_model" "Downloading $model into the resumable Stage-37 model slot."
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

run_arm() {
  local plan="$1"
  local delta="$2"
  local contrast="$3"
  local model="$4"
  local output="$5"
  local offload="$6"
  if [ -s "$output/stage36_typed_contrast_effects.csv" ]; then
    return
  fi
  run_local_model python scripts/run_stage36_typed_contrast_factorial.py \
    --plan "$plan" --stimuli-jsonl "$STIMULI" --delta-artifact "$delta" \
    --contrast-artifact "$contrast" --model "$model" --output-dir "$output" \
    --device-map auto --dtype "$DTYPE" --max-memory "$MAX_MEMORY" \
    --offload-folder "$offload" --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" --resume-from-checkpoint \
    "${MODEL_ARGS[@]}"
}

wait_for_stage36
test -s "$B2I_PLAN" && test -s "$I2B_PLAN"
test -s "$B2I_ALIGNED" && test -s "$B2I_SHUFFLED"
test -s "$I2B_ALIGNED" && test -s "$I2B_SHUFFLED"
test -s "$B2I_CONTRAST" && test -s "$I2B_CONTRAST"

MODEL_ARGS=()
if [ "$LOAD_IN_4BIT" = "1" ]; then
  MODEL_ARGS+=(--load-in-4bit)
fi

base_snapshot="$(download_model "$BASE_MODEL")"
wait_for_gpu
write_status "running_instruct_to_base_aligned" "Running held-out aligned Instruct-to-Base typed-contrast intervention."
run_arm "$I2B_PLAN" "$I2B_ALIGNED" "$I2B_CONTRAST" "$base_snapshot" "$RUN_ROOT/instruct_to_base_aligned" "$RUN_ROOT/offload/i2b_aligned"
write_status "running_instruct_to_base_shuffled" "Running shuffled-map control on the same held-out rows."
run_arm "$I2B_PLAN" "$I2B_SHUFFLED" "$I2B_CONTRAST" "$base_snapshot" "$RUN_ROOT/instruct_to_base_shuffled" "$RUN_ROOT/offload/i2b_shuffled"
clear_model_slot

instruct_snapshot="$(download_model "$INSTRUCT_MODEL")"
wait_for_gpu
write_status "running_base_to_instruct_aligned" "Running held-out aligned Base-to-Instruct typed-contrast intervention."
run_arm "$B2I_PLAN" "$B2I_ALIGNED" "$B2I_CONTRAST" "$instruct_snapshot" "$RUN_ROOT/base_to_instruct_aligned" "$RUN_ROOT/offload/b2i_aligned"
write_status "running_base_to_instruct_shuffled" "Running shuffled-map control on the same held-out rows."
run_arm "$B2I_PLAN" "$B2I_SHUFFLED" "$B2I_CONTRAST" "$instruct_snapshot" "$RUN_ROOT/base_to_instruct_shuffled" "$RUN_ROOT/offload/b2i_shuffled"
clear_model_slot

write_status "building_causal_audit" "Comparing raw, aligned, shuffled, wrong-channel, random, argmax, and leak gates."
python scripts/build_stage37_stitching_causal_audit.py \
  --raw-run-dirs "$STAGE36_ROOT/real_instruct_to_base" "$STAGE36_ROOT/real_base_to_instruct" \
  --aligned-run-dirs "$RUN_ROOT/instruct_to_base_aligned" "$RUN_ROOT/base_to_instruct_aligned" \
  --shuffled-run-dirs "$RUN_ROOT/instruct_to_base_shuffled" "$RUN_ROOT/base_to_instruct_shuffled" \
  --geometry-summary "$STITCH_ROOT/stage37_heldout_geometry_summary.csv" \
  --output-dir "$THEORY_ROOT/stitching_causal_audit"
write_status "building_geometry_function_dissociation" "Testing whether held-out Euclidean alignment predicts item-stable causal portability."
python scripts/build_stage38_geometry_function_dissociation.py \
  --geometry "$STITCH_ROOT/stage37_heldout_geometry.csv" \
  --raw-run-dirs "$STAGE36_ROOT/real_instruct_to_base" "$STAGE36_ROOT/real_base_to_instruct" \
  --aligned-run-dirs "$RUN_ROOT/instruct_to_base_aligned" "$RUN_ROOT/base_to_instruct_aligned" \
  --shuffled-run-dirs "$RUN_ROOT/instruct_to_base_shuffled" "$RUN_ROOT/base_to_instruct_shuffled" \
  --output-dir "$THEORY_ROOT/geometry_function_dissociation"
write_status "complete" "Held-out causal stitching and geometry-function dissociation audits completed."
