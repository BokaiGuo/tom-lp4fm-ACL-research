#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-Qwen/Qwen2.5-7B}"
ANCHOR_LABEL="${ANCHOR_LABEL:-qwen25_7b_base}"
MIRROR_BASE="${MIRROR_BASE:-https://hf-mirror.com}"
RUN_DIR="${RUN_DIR:-runs/download_second_text_anchor_${ANCHOR_LABEL}_$(date +%Y%m%d_%H%M%S)}"
STAGE33_RUN_DIR="${STAGE33_RUN_DIR:-runs/stage33_high_capacity_anchor_${ANCHOR_LABEL}_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$RUN_DIR"

echo "mirror snapshot anchor queue started at $(date -Is)"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "mirror_base=$MIRROR_BASE"
echo "download_run_dir=$RUN_DIR"
echo "stage33_run_dir=$STAGE33_RUN_DIR"

python scripts/download_hf_mirror_snapshot.py \
  --model "$MODEL" \
  --mirror "$MIRROR_BASE"

python scripts/build_second_text_anchor_preflight.py \
  --models "$MODEL" \
  --reference-model "Qwen/Qwen2.5-7B-Instruct" \
  --output-dir "$RUN_DIR/second_text_anchor_preflight"

python scripts/build_second_text_anchor_preflight.py
python scripts/build_second_text_anchor_candidate_rank.py

python - "$RUN_DIR/second_text_anchor_preflight/second_text_anchor_preflight_decision.json" <<'PY'
import json
import sys
from pathlib import Path

decision = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if decision.get("decision") != "second_text_anchor_preflight_ready":
    raise SystemExit(
        "anchor still not ready after mirror snapshot download: "
        + decision.get("decision", "missing_decision")
    )
PY

MODEL="$MODEL" \
ANCHOR_LABEL="$ANCHOR_LABEL" \
RUN_DIR="$STAGE33_RUN_DIR" \
ALLOW_MODEL_DOWNLOAD=0 \
PREFETCH_MODEL=0 \
bash scripts/queue_stage33_high_capacity_anchor.sh

echo "mirror snapshot anchor + Stage-33 queue finished at $(date -Is)"
