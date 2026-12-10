#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-300}"
QWEN25_STAGE33_DECISION="${QWEN25_STAGE33_DECISION:-runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713/audit/stage33_high_capacity_anchor_decision.json}"
PID_FILE="${PID_FILE:-runs/qwen25_base_functional_after_stage33_20260718.pid}"

mkdir -p "$(dirname "$PID_FILE")"
echo "$$" > "$PID_FILE"

echo "qwen25 base functional-after-stage33 watcher started at $(date -Is)"
echo "qwen25_stage33_decision=$QWEN25_STAGE33_DECISION"

while [ ! -s "$QWEN25_STAGE33_DECISION" ]; do
  echo "waiting_for_qwen25_stage33_decision=$QWEN25_STAGE33_DECISION at $(date -Is)"
  sleep "$WAIT_POLL_SECONDS"
done

MODEL="Qwen/Qwen2.5-7B" \
REPLICATION_LABEL="qwen25_7b_base_functional_layer_sweep" \
PLAN_DIR="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage25_qwen25_7b_base_functional_layer_sweep" \
RUN_DIR="runs/stage25_functional_answer_simplex_qwen25_7b_base_after_stage33_20260718" \
DEVICE_MAP="${DEVICE_MAP_QWEN25:-auto}" \
DTYPE="${DTYPE_QWEN25:-float16}" \
MAX_MEMORY="${MAX_MEMORY_QWEN25:-0=14GiB,cpu=48GiB}" \
OFFLOAD_FOLDER="${OFFLOAD_FOLDER_QWEN25_STAGE25:-runs/offload_qwen25_7b_base_stage25_20260718}" \
LOAD_IN_8BIT="${LOAD_IN_8BIT_QWEN25:-1}" \
LOAD_IN_4BIT="${LOAD_IN_4BIT_QWEN25:-0}" \
bash scripts/queue_stage25_high_capacity_functional_anchor.sh

python scripts/build_high_capacity_anchor_queue_status.py || true
python scripts/build_main_story_figure_pack.py || true

echo "qwen25 base functional-after-stage33 watcher finished at $(date -Is)"
