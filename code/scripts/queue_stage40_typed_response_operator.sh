#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MAX_GROUPS="${MAX_GROUPS:-}"
MAX_USED_MIB="${MAX_USED_MIB:-500}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_MEMORY="${MAX_MEMORY:-0=12GiB,cpu=48GiB}"
DTYPE="${DTYPE:-float16}"
MIRROR="${MIRROR:-https://hf-mirror.com}"
RUN_TAG="${RUN_TAG:-20260731}"

THEORY_ROOT="results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_20260730"
PLAN="$THEORY_ROOT/typed_response_operator_plan_20260731/stage40_typed_response_operator_plan.csv"
STIMULI="runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl"
RUN_ROOT="runs/stage40_typed_response_operator_${RUN_TAG}"
MODEL_SLOT="$RUN_ROOT/model_slot"
STATUS="$THEORY_ROOT/stage40_typed_response_operator_queue_status.md"
mkdir -p "$RUN_ROOT" "$MODEL_SLOT"

write_status() {
  {
    echo "# Stage-40 Typed Response Operator Queue"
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
  local model="$1" slug commit snapshot
  slug="models--${model//\//--}"
  write_status downloading_model "Downloading $model into the one-model resumable slot."
  HF_HOME="$MODEL_SLOT/hf" python scripts/download_hf_mirror_snapshot.py --model "$model" --mirror "$MIRROR" >&2
  commit="$(cat "$MODEL_SLOT/hf/hub/$slug/refs/main")"
  snapshot="$MODEL_SLOT/hf/hub/$slug/snapshots/$commit"
  test -s "$snapshot/model.safetensors.index.json"
  printf '%s\n' "$snapshot"
}

run_direction() {
  local direction="$1" model="$2" stage39="$3" output="$4" snapshot
  snapshot="$(download_model "$model")"
  wait_for_gpu
  write_status "running_${direction}" "Running symmetric Helmert/simplex and random response interventions."
  extra=()
  if [ -n "$MAX_GROUPS" ]; then extra+=(--max-groups "$MAX_GROUPS"); fi
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_stage40_typed_response_operator.py \
    --plan "$PLAN" --stage39-covectors "$stage39" --stimuli-jsonl "$STIMULI" \
    --model "$snapshot" --transport-direction "$direction" --output-dir "$output" \
    --device-map auto --dtype "$DTYPE" --max-memory "$MAX_MEMORY" \
    --offload-folder "$RUN_ROOT/offload/$direction" --resume-from-checkpoint \
    "${extra[@]}"
  rm -rf "$MODEL_SLOT/hf"
  mkdir -p "$MODEL_SLOT"
}

run_direction base_basis_to_instruct Qwen/Qwen2.5-7B-Instruct \
  runs/stage39_functional_metric_20260731_applied/base_to_instruct/stage39_functional_covectors.csv \
  "$RUN_ROOT/base_to_instruct"
run_direction instruct_basis_to_base Qwen/Qwen2.5-7B \
  runs/stage39_functional_metric_20260731_applied/instruct_to_base/stage39_functional_covectors.csv \
  "$RUN_ROOT/instruct_to_base"

if [ -z "$MAX_GROUPS" ]; then
  write_status building_audit "Building the complete symmetric response-operator audit."
  python scripts/build_stage40_typed_response_operator_audit.py \
    --response-csvs "$RUN_ROOT/base_to_instruct/stage40_typed_response_operator.csv" "$RUN_ROOT/instruct_to_base/stage40_typed_response_operator.csv" \
    --output-dir "$THEORY_ROOT/typed_response_operator_audit_20260731"
  write_status complete "Real bidirectional typed response-operator audit completed."
else
  write_status smoke_complete "Real bidirectional one-group response-operator smoke completed."
fi
