#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-Qwen/Qwen3-8B}"
REPLICATION_LABEL="${REPLICATION_LABEL:-qwen3_8b_functional_layer_sweep}"
FUNCTIONAL_LAYERS="${FUNCTIONAL_LAYERS:--16,-12,-10,-8,-6,-4,-2,-1}"
PLAN_DIR="${PLAN_DIR:-results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage25_${REPLICATION_LABEL}}"
PLAN="${PLAN:-$PLAN_DIR/stage25_functional_answer_simplex_model_family_plan.csv}"
STIMULI_JSONL="${STIMULI_JSONL:-runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl}"
RUN_DIR="${RUN_DIR:-runs/stage25_functional_answer_simplex_${REPLICATION_LABEL}_$(date +%Y%m%d_%H%M%S)}"
MAX_USED_MIB="${MAX_USED_MIB:-3500}"
POLL_SECONDS="${POLL_SECONDS:-120}"
PROGRESS_EVERY="${PROGRESS_EVERY:-40}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-40}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DTYPE="${DTYPE:-float16}"
MAX_MEMORY="${MAX_MEMORY:-0=14GiB,cpu=48GiB}"
OFFLOAD_FOLDER="${OFFLOAD_FOLDER:-runs/offload_${REPLICATION_LABEL}}"
LOAD_IN_8BIT="${LOAD_IN_8BIT:-1}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"

mkdir -p "$RUN_DIR" "$PLAN_DIR" "$OFFLOAD_FOLDER"

echo "stage25 high-capacity functional anchor queue started at $(date -Is)"
echo "model=$MODEL"
echo "replication_label=$REPLICATION_LABEL"
echo "functional_layers=$FUNCTIONAL_LAYERS"
echo "plan_dir=$PLAN_DIR"
echo "run_dir=$RUN_DIR"
echo "device_map=$DEVICE_MAP dtype=$DTYPE max_memory=${MAX_MEMORY:-<unset>} offload_folder=${OFFLOAD_FOLDER:-<unset>} load_in_8bit=$LOAD_IN_8BIT load_in_4bit=$LOAD_IN_4BIT"

python scripts/build_stage25_functional_answer_simplex_model_family_plan.py \
  --replication-model "$MODEL" \
  --replication-label "$REPLICATION_LABEL" \
  --functional-layers="$FUNCTIONAL_LAYERS" \
  --output-dir "$PLAN_DIR"

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not available; cannot run real Stage-25 high-capacity functional anchor" >&2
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

python scripts/build_stage25_functional_answer_simplex_model_family_audit.py \
  --run-dirs "$RUN_DIR" \
  --replication-model "$MODEL" \
  --replication-label "$REPLICATION_LABEL" \
  --functional-layers="$FUNCTIONAL_LAYERS" \
  --output-dir "$PLAN_DIR"

echo "stage25 high-capacity functional anchor queue finished at $(date -Is)"
