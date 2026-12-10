#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="${STAMP:-20260718}"
WAIT_PID_FILE="${WAIT_PID_FILE:-runs/all_model_all_experiments_${STAMP}.pid}"
ROOT_DIR="${ROOT_DIR:-runs/all_model_vl_supported_experiments_${STAMP}}"
STATUS_DIR="${STATUS_DIR:-results/oral_readiness_pack_20260707/all_model_vl_supported_experiments_${STAMP}}"
PID_FILE="${PID_FILE:-runs/all_model_vl_supported_experiments_${STAMP}.pid}"
POLL_SECONDS="${POLL_SECONDS:-300}"
MAX_USED_MIB="${MAX_USED_MIB:-3500}"

mkdir -p "$ROOT_DIR/logs" "$STATUS_DIR" "$(dirname "$PID_FILE")"
echo "$$" > "$PID_FILE"

timestamp() {
  date -Is
}

wait_for_pid_file() {
  local pid_file="$1"
  if [ ! -s "$pid_file" ]; then
    return 0
  fi
  local pid
  pid="$(cat "$pid_file")"
  while [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; do
    echo "waiting_for_all_model_text_queue_pid=$pid at $(timestamp)"
    sleep "$POLL_SECONDS"
  done
}

run_vl_anchor() {
  local model="$1"
  local label="$2"
  local plan_dir="$STATUS_DIR/$label/stage33b_vl_text_decoder_anchor"
  local run_dir="$ROOT_DIR/$label/stage33b_vl_text_decoder_anchor"
  local expected="$plan_dir/stage33_high_capacity_anchor_decision.json"
  local log="$ROOT_DIR/logs/${label}__stage33b_vl_text_decoder_anchor.log"
  if [ -s "$expected" ]; then
    echo "$label skipped_existing_complete expected=$expected"
    return 0
  fi
  (
    set -e
    echo "vl row started at $(timestamp)"
    MODEL="$model" \
    ANCHOR_LABEL="${label}_vl_text_decoder_anchor" \
    ANCHOR_ROLE="all_model_vl_text_decoder_boundary" \
    PLAN_DIR="$plan_dir" \
    RUN_DIR="$run_dir" \
    WAIT_FOR_MAIN_STAGE33=0 \
    MAX_USED_MIB="$MAX_USED_MIB" \
    POLL_SECONDS="$POLL_SECONDS" \
    bash scripts/queue_stage33b_vl_text_decoder_anchor.sh
    echo "vl row finished at $(timestamp)"
  ) > "$log" 2>&1
}

{
  echo "# All-Model VL-Supported Experiment Queue"
  echo
  echo "- Started: \`$(timestamp)\`"
  echo "- Wait PID file: \`$WAIT_PID_FILE\`"
  echo "- Scope: VL models are evaluated only on the repo-supported text-decoder fallback, not the full text-only experiment matrix."
} > "$STATUS_DIR/all_model_vl_supported_experiments_status.md"

wait_for_pid_file "$WAIT_PID_FILE"

run_vl_anchor "Qwen/Qwen2.5-VL-3B-Instruct" "qwen25_vl_3b"
run_vl_anchor "Qwen/Qwen2.5-VL-7B-Instruct" "qwen25_vl_7b"

python scripts/build_high_capacity_anchor_queue_status.py || true
python scripts/build_main_story_figure_pack.py || true

{
  echo "# All-Model VL-Supported Experiment Queue"
  echo
  echo "- Finished: \`$(timestamp)\`"
  echo "- Qwen2.5-VL-3B status: \`$STATUS_DIR/qwen25_vl_3b/stage33b_vl_text_decoder_anchor/stage33_high_capacity_anchor_decision.json\`"
  echo "- Qwen2.5-VL-7B status: \`$STATUS_DIR/qwen25_vl_7b/stage33b_vl_text_decoder_anchor/stage33_high_capacity_anchor_decision.json\`"
} >> "$STATUS_DIR/all_model_vl_supported_experiments_status.md"
