#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-300}"
QWEN3_DECISION_PATH="${QWEN3_DECISION_PATH:-runs/stage33_high_capacity_anchor_qwen3_8b_offload_after_qwen25_20260713/audit/stage33_high_capacity_anchor_decision.json}"

export MODEL="${MODEL:-Qwen/Qwen2.5-7B}"
export ANCHOR_LABEL="${ANCHOR_LABEL:-qwen25_7b_base}"
export MIRROR_BASE="${MIRROR_BASE:-https://hf-mirror.com}"
export RUN_DIR="${RUN_DIR:-runs/download_second_text_anchor_qwen25_7b_base_after_qwen3_20260713}"
export STAGE33_RUN_DIR="${STAGE33_RUN_DIR:-runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713}"

MONITOR_PID_FILE="${MONITOR_PID_FILE:-runs/resume_qwen25_after_qwen3_20260713.pid}"
TARGET_DECISION="$STAGE33_RUN_DIR/audit/stage33_high_capacity_anchor_decision.json"

mkdir -p "$RUN_DIR" "$STAGE33_RUN_DIR" "$(dirname "$MONITOR_PID_FILE")"
echo "$$" > "$MONITOR_PID_FILE"
echo "$$" > "$RUN_DIR/queue.pid"

echo "qwen25 base after-qwen3 watcher started at $(date -Is)"
echo "qwen3_decision_path=$QWEN3_DECISION_PATH"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "download_run_dir=$RUN_DIR"
echo "stage33_run_dir=$STAGE33_RUN_DIR"

while [ ! -s "$QWEN3_DECISION_PATH" ]; do
  echo "waiting_for_qwen3_stage33_decision=$QWEN3_DECISION_PATH at $(date -Is)"
  sleep "$WAIT_POLL_SECONDS"
done

if [ -s "$TARGET_DECISION" ]; then
  echo "qwen25 target audit already exists: $TARGET_DECISION"
  exit 0
fi

echo "qwen3 audit decision found; starting Qwen2.5-base mirror resume + Stage-33 at $(date -Is)"
bash scripts/queue_mirror_snapshot_anchor_then_stage33.sh
echo "qwen25 base after-qwen3 queue finished at $(date -Is)"
