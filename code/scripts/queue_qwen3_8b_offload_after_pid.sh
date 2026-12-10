#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_FOR_PID="${WAIT_FOR_PID:-}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-300}"

export MODEL="${MODEL:-Qwen/Qwen3-8B}"
export ANCHOR_LABEL="${ANCHOR_LABEL:-qwen3_8b}"
export MIRROR_BASE="${MIRROR_BASE:-https://hf-mirror.com}"
export RUN_DIR="${RUN_DIR:-runs/download_second_text_anchor_${ANCHOR_LABEL}_offload_${STAMP}}"
export STAGE33_RUN_DIR="${STAGE33_RUN_DIR:-runs/stage33_high_capacity_anchor_${ANCHOR_LABEL}_offload_${STAMP}}"

export DEVICE_MAP="${DEVICE_MAP:-auto}"
export DTYPE="${DTYPE:-float16}"
export MAX_MEMORY="${MAX_MEMORY:-0=14GiB,cpu=48GiB}"
export OFFLOAD_FOLDER="${OFFLOAD_FOLDER:-runs/offload_${ANCHOR_LABEL}_${STAMP}}"
export LOAD_IN_8BIT="${LOAD_IN_8BIT:-1}"
export LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"

mkdir -p "$RUN_DIR" "$STAGE33_RUN_DIR" "$OFFLOAD_FOLDER"

echo "qwen3 offload queue started at $(date -Is)"
echo "wait_for_pid=${WAIT_FOR_PID:-<none>}"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "download_run_dir=$RUN_DIR"
echo "stage33_run_dir=$STAGE33_RUN_DIR"
echo "device_map=$DEVICE_MAP dtype=$DTYPE max_memory=$MAX_MEMORY offload_folder=$OFFLOAD_FOLDER load_in_8bit=$LOAD_IN_8BIT load_in_4bit=$LOAD_IN_4BIT"

if [ -n "$WAIT_FOR_PID" ]; then
  while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
    echo "waiting_for_pid=$WAIT_FOR_PID at $(date -Is)"
    sleep "$WAIT_POLL_SECONDS"
  done
fi

bash scripts/queue_mirror_snapshot_anchor_then_stage33.sh

echo "qwen3 offload queue finished at $(date -Is)"
