#!/usr/bin/env bash
set -euo pipefail

WAIT_FOR_PID="${WAIT_FOR_PID:?set WAIT_FOR_PID to the queue pid to wait for}"
MODEL="${MODEL:?set MODEL to the anchor model}"
ANCHOR_LABEL="${ANCHOR_LABEL:?set ANCHOR_LABEL to the anchor label}"
RUN_DIR="${RUN_DIR:?set RUN_DIR to the mirror download run directory}"
STAGE33_RUN_DIR="${STAGE33_RUN_DIR:?set STAGE33_RUN_DIR to the Stage-33 run directory}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-120}"

echo "requeue-if-needed watcher started at $(date -Is)"
echo "wait_for_pid=$WAIT_FOR_PID"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "run_dir=$RUN_DIR"
echo "stage33_run_dir=$STAGE33_RUN_DIR"

while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
  sleep "$WAIT_POLL_SECONDS"
done

echo "waited pid exited at $(date -Is)"

if [ -f "$STAGE33_RUN_DIR/audit/stage33_high_capacity_anchor_decision.json" ]; then
  echo "run-specific Stage-33 audit already exists; no requeue needed"
  python scripts/build_high_capacity_anchor_queue_status.py || true
  python scripts/build_main_story_figure_pack.py || true
  exit 0
fi

echo "no run-specific Stage-33 audit found; requeueing mirror snapshot + Stage-33 with resumable downloader"

MODEL="$MODEL" \
ANCHOR_LABEL="$ANCHOR_LABEL" \
RUN_DIR="$RUN_DIR" \
STAGE33_RUN_DIR="$STAGE33_RUN_DIR" \
bash scripts/queue_mirror_snapshot_anchor_then_stage33.sh

python scripts/build_high_capacity_anchor_queue_status.py || true
python scripts/build_main_story_figure_pack.py || true

echo "requeue-if-needed watcher finished at $(date -Is)"
