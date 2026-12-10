#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="${STAMP:-20260730}"
RUN_TAG="${RUN_TAG:-$STAMP}"
AUDIT_DIR_NAME="${AUDIT_DIR_NAME:-functional_metric_audit}"
MIRROR="${MIRROR:-https://hf-mirror.com}"
MAX_USED_MIB="${MAX_USED_MIB:-500}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_MEMORY="${MAX_MEMORY:-0=12GiB,cpu=48GiB}"
DTYPE="${DTYPE:-float16}"
MAX_GROUPS="${MAX_GROUPS:-}"

THEORY_ROOT="results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_${STAMP}"
PLAN="$THEORY_ROOT/functional_metric_plan/stage39_functional_metric_plan.csv"
STITCH="$THEORY_ROOT/stitching"
RUN_ROOT="runs/stage39_functional_metric_${RUN_TAG}"
MODEL_SLOT="$RUN_ROOT/model_slot"
STATUS="$THEORY_ROOT/stage39_functional_metric_queue_status.md"
STIMULI="runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl"
CAUSAL_ITEMS="$THEORY_ROOT/geometry_function_dissociation/stage38_geometry_function_items.csv"

mkdir -p "$RUN_ROOT" "$MODEL_SLOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

write_status() {
  {
    echo "# Stage-39 Functional Metric Queue"
    echo
    echo "- Host runtime clock: $(date -Is)"
    echo "- Phase: \`$1\`"
    echo "- Detail: $2"
    echo "- MAX_GROUPS: \`${MAX_GROUPS:-full}\`"
  } > "$STATUS"
}

wait_for_gpu() {
  while true; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
    if [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -le "$MAX_USED_MIB" ]; then return; fi
    write_status waiting_for_gpu "GPU memory used=${used}MiB; threshold=${MAX_USED_MIB}MiB."
    sleep "$POLL_SECONDS"
  done
}

download_model() {
  local model="$1"
  local slug="models--${model//\//--}"
  write_status downloading_model "Downloading $model into a resumable one-model slot."
  HF_HOME="$MODEL_SLOT/hf" python scripts/download_hf_mirror_snapshot.py --model "$model" --mirror "$MIRROR" >&2
  local commit snapshot
  commit="$(cat "$MODEL_SLOT/hf/hub/$slug/refs/main")"
  snapshot="$MODEL_SLOT/hf/hub/$slug/snapshots/$commit"
  test -s "$snapshot/config.json"
  test -s "$snapshot/model.safetensors.index.json"
  printf '%s\n' "$snapshot"
}

run_direction() {
  local direction="$1" model="$2" raw="$3" aligned="$4" shuffled="$5" output="$6"
  local snapshot
  snapshot="$(download_model "$model")"
  wait_for_gpu
  write_status "running_${direction}" "Extracting target, wrong, and random downstream covectors."
  extra=()
  if [ -n "$MAX_GROUPS" ]; then extra+=(--max-groups "$MAX_GROUPS"); fi
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_stage39_functional_covectors.py \
    --plan "$PLAN" --stimuli-jsonl "$STIMULI" --raw-deltas "$raw" \
    --aligned-deltas "$aligned" --shuffled-deltas "$shuffled" \
    --model "$snapshot" --transport-direction "$direction" --output-dir "$output" \
    --device-map auto --dtype "$DTYPE" --max-memory "$MAX_MEMORY" \
    --offload-folder "$RUN_ROOT/offload/$direction" --resume-from-checkpoint \
    "${extra[@]}"
  rm -rf "$MODEL_SLOT/hf"
  mkdir -p "$MODEL_SLOT"
}

test -s "$PLAN" && test -s "$CAUSAL_ITEMS"
run_direction base_basis_to_instruct Qwen/Qwen2.5-7B-Instruct \
  runs/stage35_factorial_checkpoint_transport_20260729/artifacts/qwen25_7b_base_factorial.pt \
  "$STITCH/stage37_base_to_instruct_aligned_deltas.pt" \
  "$STITCH/stage37_base_to_instruct_shuffled_deltas.pt" \
  "$RUN_ROOT/base_to_instruct"
run_direction instruct_basis_to_base Qwen/Qwen2.5-7B \
  runs/stage35_factorial_checkpoint_transport_20260729/artifacts/qwen25_7b_instruct_factorial.pt \
  "$STITCH/stage37_instruct_to_base_aligned_deltas.pt" \
  "$STITCH/stage37_instruct_to_base_shuffled_deltas.pt" \
  "$RUN_ROOT/instruct_to_base"

if [ -z "$MAX_GROUPS" ]; then
  write_status building_audit "Running the preregistered bidirectional predictor gate."
  python scripts/build_stage39_functional_metric_audit.py \
    --covector-csvs "$RUN_ROOT/base_to_instruct/stage39_functional_covectors.csv" "$RUN_ROOT/instruct_to_base/stage39_functional_covectors.csv" \
    --causal-items "$CAUSAL_ITEMS" --output-dir "$THEORY_ROOT/$AUDIT_DIR_NAME"
  write_status complete "Real bidirectional covectors and predictive audit completed."
else
  write_status smoke_complete "Real smoke completed; no scientific audit was promoted."
fi
