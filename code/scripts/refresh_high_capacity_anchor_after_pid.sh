#!/usr/bin/env bash
set -euo pipefail

WAIT_FOR_PID="${WAIT_FOR_PID:?set WAIT_FOR_PID to the queue pid to wait for}"
RUN_DIR="${RUN_DIR:?set RUN_DIR to the Stage-33 run directory}"
ANCHOR_MODEL="${ANCHOR_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
ANCHOR_LABEL="${ANCHOR_LABEL:-deepseek_r1_distill_qwen_7b}"
POLL_SECONDS="${POLL_SECONDS:-60}"

echo "post Stage-33 refresh watcher started at $(date -Is)"
echo "wait_for_pid=$WAIT_FOR_PID"
echo "run_dir=$RUN_DIR"
echo "anchor_model=$ANCHOR_MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "poll_seconds=$POLL_SECONDS"

while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
  sleep "$POLL_SECONDS"
done

echo "waited pid exited at $(date -Is)"

if [ -f "$RUN_DIR/stage20_readout_subspace_summary.csv" ]; then
  python scripts/build_stage33_high_capacity_anchor_audit.py \
    --run-dirs "$RUN_DIR" \
    --anchor-model "$ANCHOR_MODEL" \
    --anchor-label "$ANCHOR_LABEL"
  python scripts/build_stage33_high_capacity_anchor_audit.py \
    --run-dirs "$RUN_DIR" \
    --anchor-model "$ANCHOR_MODEL" \
    --anchor-label "$ANCHOR_LABEL" \
    --output-dir "$RUN_DIR/audit"
else
  echo "no completed stage20 summary found at $RUN_DIR/stage20_readout_subspace_summary.csv; skipping audit rebuild"
fi

python scripts/build_high_capacity_anchor_queue_status.py
python scripts/build_main_story_figure_pack.py

echo "post Stage-33 refresh watcher finished at $(date -Is)"
