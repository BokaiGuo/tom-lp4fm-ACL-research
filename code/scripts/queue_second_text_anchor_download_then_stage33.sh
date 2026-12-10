#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
ANCHOR_LABEL="${ANCHOR_LABEL:-deepseek_r1_distill_qwen_7b}"
DOWNLOAD_RUN_DIR="${DOWNLOAD_RUN_DIR:-runs/download_second_text_anchor_deepseek_$(date +%Y%m%d_%H%M%S)}"
STAGE33_RUN_DIR="${STAGE33_RUN_DIR:-runs/stage33_high_capacity_anchor_deepseek_complete_$(date +%Y%m%d_%H%M%S)}"
DOWNLOAD_RETRIES="${DOWNLOAD_RETRIES:-100}"
DOWNLOAD_SLEEP_SECONDS="${DOWNLOAD_SLEEP_SECONDS:-45}"
DOWNLOAD_MAX_WORKERS="${DOWNLOAD_MAX_WORKERS:-1}"

mkdir -p "$DOWNLOAD_RUN_DIR"

echo "second text-anchor download queue started at $(date -Is)"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "download_run_dir=$DOWNLOAD_RUN_DIR"
echo "stage33_run_dir=$STAGE33_RUN_DIR"
echo "download_retries=$DOWNLOAD_RETRIES sleep=$DOWNLOAD_SLEEP_SECONDS max_workers=$DOWNLOAD_MAX_WORKERS"

export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"

python scripts/download_second_text_anchor.py \
  --model "$MODEL" \
  --retries "$DOWNLOAD_RETRIES" \
  --sleep-seconds "$DOWNLOAD_SLEEP_SECONDS" \
  --max-workers "$DOWNLOAD_MAX_WORKERS"

python scripts/build_second_text_anchor_preflight.py \
  --models "$MODEL" \
  --reference-model "Qwen/Qwen2.5-7B-Instruct" \
  --output-dir "$DOWNLOAD_RUN_DIR/second_text_anchor_preflight"

python scripts/build_second_text_anchor_preflight.py

python - "$DOWNLOAD_RUN_DIR/second_text_anchor_preflight/second_text_anchor_preflight_decision.json" <<'PY'
import json
import sys
from pathlib import Path

decision = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if decision.get("decision") != "second_text_anchor_preflight_ready":
    raise SystemExit(
        "second text anchor still not ready after download: "
        + decision.get("decision", "missing_decision")
    )
PY

MODEL="$MODEL" \
ANCHOR_LABEL="$ANCHOR_LABEL" \
RUN_DIR="$STAGE33_RUN_DIR" \
ALLOW_MODEL_DOWNLOAD=0 \
PREFETCH_MODEL=0 \
scripts/queue_stage33_high_capacity_anchor.sh

echo "second text-anchor download + Stage-33 queue finished at $(date -Is)"
