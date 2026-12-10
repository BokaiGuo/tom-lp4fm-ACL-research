#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="${STAMP:-20260729}"
RESEARCH_DATE="${RESEARCH_DATE:-2026-07-29}"
MAX_USED_MIB="${MAX_USED_MIB:-500}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_MEMORY="${MAX_MEMORY:-0=12GiB,cpu=48GiB}"
DTYPE="${DTYPE:-float16}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
PROGRESS_EVERY="${PROGRESS_EVERY:-20}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"

REFERENCE_MODEL="Qwen/Qwen2.5-7B-Instruct"
BASE_MODEL="Qwen/Qwen2.5-7B"
MIRROR="${MIRROR:-https://hf-mirror.com}"
STAGE24_PLAN="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage24_answer_simplex_subspace_plan.csv"
STIMULI="runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl"
SOURCE_EFFECTS="runs/stage24_answer_simplex_qwen25_7b_20260710/stage20_readout_subspace_effects.csv"

ROOT="runs/stage34_checkpoint_basis_transport_${STAMP}"
RESULT_ROOT="results/oral_readiness_pack_20260707/stage34_checkpoint_basis_transport_${STAMP}"
CONTROL_RUN="$ROOT/qwen25_7b_instruct_corrected_wrong_channel"
I2B_PLAN_DIR="$RESULT_ROOT/instruct_basis_to_base"
B2I_PLAN_DIR="$RESULT_ROOT/base_basis_to_instruct"
I2B_RUN="$ROOT/instruct_basis_to_base"
B2I_RUN="$ROOT/base_basis_to_instruct"
I2B_BASIS="$ROOT/bases/qwen25_7b_instruct_basis.pt"
B2I_BASIS="$ROOT/bases/qwen25_7b_base_basis.pt"
STATUS="$RESULT_ROOT/stage34_queue_status.md"
MODEL_SLOT="$ROOT/model_slot"

mkdir -p "$ROOT" "$RESULT_ROOT" "$ROOT/bases" "$ROOT/offload" "$MODEL_SLOT"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

write_status() {
  local phase="$1"
  local detail="$2"
  {
    echo "# Stage-34 Queue Status"
    echo
    echo "- Research date: $RESEARCH_DATE"
    echo "- Host runtime clock: $(date -Is) (operational timestamp only)"
    echo "- Phase: \`$phase\`"
    echo "- Detail: $detail"
    echo "- Control re-audit: \`$CONTROL_RUN\`"
    echo "- Instruct basis -> Base: \`$I2B_RUN\`"
    echo "- Base basis -> Instruct: \`$B2I_RUN\`"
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

model_args=(
  --device-map auto
  --dtype "$DTYPE"
  --max-memory "$MAX_MEMORY"
)
if [ "$LOAD_IN_4BIT" = "1" ]; then
  model_args+=(--load-in-4bit)
fi

download_model() {
  local model="$1"
  local model_slug="models--${model//\//--}"
  write_status "downloading_model" "Downloading $model into the resumable Stage-34 model slot."
  HF_HOME="$MODEL_SLOT/hf" python scripts/download_hf_mirror_snapshot.py \
    --model "$model" \
    --mirror "$MIRROR" >&2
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

write_status "building_transport_plans" "Corrected Stage-24 audit complete; building bidirectional plans."
python scripts/build_stage34_checkpoint_basis_transport_plan.py \
  --basis-source-model "$REFERENCE_MODEL" \
  --basis-source-label qwen25_7b_instruct \
  --target-model "$BASE_MODEL" \
  --target-label qwen25_7b_base \
  --transport-label instruct_basis_to_base \
  --output-dir "$I2B_PLAN_DIR"
python scripts/build_stage34_checkpoint_basis_transport_plan.py \
  --basis-source-model "$BASE_MODEL" \
  --basis-source-label qwen25_7b_base \
  --target-model "$REFERENCE_MODEL" \
  --target-label qwen25_7b_instruct \
  --transport-label base_basis_to_instruct \
  --output-dir "$B2I_PLAN_DIR"

instruct_snapshot=""
if [ ! -s "$RESULT_ROOT/corrected_wrong_channel_reaudit/stage24_answer_simplex_subspace_decision.json" ] || [ ! -s "$I2B_BASIS" ]; then
  instruct_snapshot="$(download_model "$REFERENCE_MODEL")"
fi

if [ ! -s "$RESULT_ROOT/corrected_wrong_channel_reaudit/stage24_answer_simplex_subspace_decision.json" ]; then
  write_status "corrected_wrong_channel_reaudit" "Preparing trusted 360-row seed and recomputing the 120 true wrong-channel rows."
  if [ ! -s "$CONTROL_RUN/stage20_readout_subspace_effects.partial.csv" ]; then
    python scripts/prepare_stage20_control_reaudit.py \
      --source-effects "$SOURCE_EFFECTS" \
      --output-dir "$CONTROL_RUN" \
      --drop-patch-types wrong_channel_answer_simplex_subspace
  fi
  wait_for_gpu
  run_local_model python scripts/run_stage20_readout_subspace_interventions.py \
    --plan "$STAGE24_PLAN" \
    --stimuli-jsonl "$STIMULI" \
    --model "$instruct_snapshot" \
    --output-dir "$CONTROL_RUN" \
    "${model_args[@]}" \
    --offload-folder "$ROOT/offload/control_reaudit" \
    --refresh-token-positions \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
  python scripts/build_stage24_answer_simplex_subspace_audit.py \
    --run-dirs "$CONTROL_RUN" \
    --output-dir "$RESULT_ROOT/corrected_wrong_channel_reaudit"
fi

if [ ! -s "$I2B_BASIS" ]; then
  write_status "exporting_instruct_basis" "Exporting the source checkpoint answer-simplex basis."
  wait_for_gpu
  run_local_model python scripts/export_stage34_answer_simplex_basis.py \
    --plan "$I2B_PLAN_DIR/stage34_checkpoint_basis_transport_plan.csv" \
    --stimuli-jsonl "$STIMULI" \
    --model "$instruct_snapshot" \
    --output "$I2B_BASIS" \
    "${model_args[@]}" \
    --offload-folder "$ROOT/offload/export_instruct"
fi
clear_model_slot

base_snapshot=""
if [ ! -s "$RESULT_ROOT/instruct_basis_to_base_audit/stage34_checkpoint_basis_transport_decision.json" ] || [ ! -s "$B2I_BASIS" ]; then
  base_snapshot="$(download_model "$BASE_MODEL")"
fi

if [ ! -s "$RESULT_ROOT/instruct_basis_to_base_audit/stage34_checkpoint_basis_transport_decision.json" ]; then
  write_status "running_instruct_basis_to_base" "Running transported/native/control arms on Qwen2.5-7B base."
  wait_for_gpu
  run_local_model python scripts/run_stage20_readout_subspace_interventions.py \
    --plan "$I2B_PLAN_DIR/stage34_checkpoint_basis_transport_plan.csv" \
    --stimuli-jsonl "$STIMULI" \
    --model "$base_snapshot" \
    --output-dir "$I2B_RUN" \
    --external-readout-basis "$I2B_BASIS" \
    "${model_args[@]}" \
    --offload-folder "$ROOT/offload/i2b" \
    --refresh-token-positions \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
  python scripts/build_stage34_checkpoint_basis_transport_audit.py \
    --run-dirs "$I2B_RUN" \
    --basis-artifacts "$I2B_BASIS" \
    --output-dir "$RESULT_ROOT/instruct_basis_to_base_audit"
fi

if [ ! -s "$B2I_BASIS" ]; then
  write_status "exporting_base_basis" "Exporting the reverse source checkpoint answer-simplex basis."
  wait_for_gpu
  run_local_model python scripts/export_stage34_answer_simplex_basis.py \
    --plan "$B2I_PLAN_DIR/stage34_checkpoint_basis_transport_plan.csv" \
    --stimuli-jsonl "$STIMULI" \
    --model "$base_snapshot" \
    --output "$B2I_BASIS" \
    "${model_args[@]}" \
    --offload-folder "$ROOT/offload/export_base"
fi
clear_model_slot

if [ ! -s "$B2I_RUN/stage20_readout_subspace_effects.csv" ]; then
  instruct_snapshot="$(download_model "$REFERENCE_MODEL")"
  write_status "running_base_basis_to_instruct" "Running reverse transported/native/control arms on Qwen2.5-7B-Instruct."
  wait_for_gpu
  run_local_model python scripts/run_stage20_readout_subspace_interventions.py \
    --plan "$B2I_PLAN_DIR/stage34_checkpoint_basis_transport_plan.csv" \
    --stimuli-jsonl "$STIMULI" \
    --model "$instruct_snapshot" \
    --output-dir "$B2I_RUN" \
    --external-readout-basis "$B2I_BASIS" \
    "${model_args[@]}" \
    --offload-folder "$ROOT/offload/b2i" \
    --refresh-token-positions \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
  clear_model_slot
fi

write_status "building_combined_audit" "Both transport directions completed; computing transport gates and basis angles."
python scripts/build_stage34_checkpoint_basis_transport_audit.py \
  --run-dirs "$I2B_RUN" "$B2I_RUN" \
  --basis-artifacts "$I2B_BASIS" "$B2I_BASIS" \
  --output-dir "$RESULT_ROOT/combined_audit"

write_status "complete" "Corrected control audit and bidirectional Stage-34 transport audit completed."
echo "Stage-34 queue completed at $(date -Is)"
