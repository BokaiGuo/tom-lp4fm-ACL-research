#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-300}"
QWEN3_STAGE33_DECISION="${QWEN3_STAGE33_DECISION:-runs/stage33_high_capacity_anchor_qwen3_8b_offload_after_qwen25_20260713/audit/stage33_high_capacity_anchor_decision.json}"
QWEN25_STAGE33_DECISION="${QWEN25_STAGE33_DECISION:-runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713/audit/stage33_high_capacity_anchor_decision.json}"

PID_FILE="${PID_FILE:-runs/high_capacity_more_experiments_after_download_20260713.pid}"
mkdir -p "$(dirname "$PID_FILE")"
echo "$$" > "$PID_FILE"

echo "high-capacity more-experiments cascade started at $(date -Is)"
echo "qwen3_stage33_decision=$QWEN3_STAGE33_DECISION"
echo "qwen25_stage33_decision=$QWEN25_STAGE33_DECISION"

wait_for_file() {
  local path="$1"
  local label="$2"
  while [ ! -s "$path" ]; do
    echo "waiting_for_${label}=$path at $(date -Is)"
    sleep "$WAIT_POLL_SECONDS"
  done
}

run_qwen3_functional_diagnostic() {
  local decision_path="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage25_qwen3_8b_functional_layer_sweep/stage25_functional_answer_simplex_model_family_decision.json"
  if [ -s "$decision_path" ]; then
    echo "qwen3 functional diagnostic already exists: $decision_path"
    return
  fi
  MODEL="Qwen/Qwen3-8B" \
  REPLICATION_LABEL="qwen3_8b_functional_layer_sweep" \
  PLAN_DIR="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage25_qwen3_8b_functional_layer_sweep" \
  RUN_DIR="runs/stage25_functional_answer_simplex_qwen3_8b_after_stage33_20260713" \
  DEVICE_MAP="${DEVICE_MAP:-auto}" \
  DTYPE="${DTYPE:-float16}" \
  MAX_MEMORY="${MAX_MEMORY:-0=14GiB,cpu=48GiB}" \
  OFFLOAD_FOLDER="${OFFLOAD_FOLDER_QWEN3:-runs/offload_qwen3_8b_stage25_20260713}" \
  LOAD_IN_8BIT="${LOAD_IN_8BIT:-1}" \
  LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}" \
  bash scripts/queue_stage25_high_capacity_functional_anchor.sh
}

run_qwen25_stage33() {
  local decision_path="$QWEN25_STAGE33_DECISION"
  if [ -s "$decision_path" ]; then
    echo "qwen25 Stage-33 audit already exists: $decision_path"
    return
  fi
  mkdir -p runs/download_second_text_anchor_qwen25_7b_base_after_qwen3_20260713
  echo "$$" > runs/download_second_text_anchor_qwen25_7b_base_after_qwen3_20260713/queue.pid
  MODEL="Qwen/Qwen2.5-7B" \
  ANCHOR_LABEL="qwen25_7b_base" \
  RUN_DIR="runs/download_second_text_anchor_qwen25_7b_base_after_qwen3_20260713" \
  STAGE33_RUN_DIR="runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713" \
  DEVICE_MAP="${DEVICE_MAP_QWEN25:-auto}" \
  DTYPE="${DTYPE_QWEN25:-float16}" \
  MAX_MEMORY="${MAX_MEMORY_QWEN25:-0=14GiB,cpu=48GiB}" \
  OFFLOAD_FOLDER="${OFFLOAD_FOLDER_QWEN25:-runs/offload_qwen25_7b_base_stage33_20260713}" \
  LOAD_IN_8BIT="${LOAD_IN_8BIT_QWEN25:-1}" \
  LOAD_IN_4BIT="${LOAD_IN_4BIT_QWEN25:-0}" \
  bash scripts/queue_mirror_snapshot_anchor_then_stage33.sh
}

run_qwen25_functional_diagnostic() {
  local decision_path="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage25_qwen25_7b_base_functional_layer_sweep/stage25_functional_answer_simplex_model_family_decision.json"
  if [ -s "$decision_path" ]; then
    echo "qwen25 functional diagnostic already exists: $decision_path"
    return
  fi
  MODEL="Qwen/Qwen2.5-7B" \
  REPLICATION_LABEL="qwen25_7b_base_functional_layer_sweep" \
  PLAN_DIR="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage25_qwen25_7b_base_functional_layer_sweep" \
  RUN_DIR="runs/stage25_functional_answer_simplex_qwen25_7b_base_after_stage33_20260713" \
  DEVICE_MAP="${DEVICE_MAP_QWEN25:-auto}" \
  DTYPE="${DTYPE_QWEN25:-float16}" \
  MAX_MEMORY="${MAX_MEMORY_QWEN25:-0=14GiB,cpu=48GiB}" \
  OFFLOAD_FOLDER="${OFFLOAD_FOLDER_QWEN25_STAGE25:-runs/offload_qwen25_7b_base_stage25_20260713}" \
  LOAD_IN_8BIT="${LOAD_IN_8BIT_QWEN25:-1}" \
  LOAD_IN_4BIT="${LOAD_IN_4BIT_QWEN25:-0}" \
  bash scripts/queue_stage25_high_capacity_functional_anchor.sh
}

wait_for_file "$QWEN3_STAGE33_DECISION" "qwen3_stage33_decision"
run_qwen3_functional_diagnostic

run_qwen25_stage33
wait_for_file "$QWEN25_STAGE33_DECISION" "qwen25_stage33_decision"
run_qwen25_functional_diagnostic

python scripts/build_high_capacity_anchor_queue_status.py || true
python scripts/build_main_story_figure_pack.py || true

echo "high-capacity more-experiments cascade finished at $(date -Is)"
