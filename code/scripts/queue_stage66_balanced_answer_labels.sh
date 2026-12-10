#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage66_balanced_answer_labels_20260930
OUT=results/coling2027/stage66_balanced_answer_labels_20260930
SOURCE=results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl
MANIFEST="$ROOT/manifest.jsonl"
MANIFEST_DECISION="$OUT/manifest_decision.json"
SCORES="$ROOT/qwen25_7b_balanced_answer_label_scores.csv"
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
EXPECTED_ROWS=11520

mkdir -p "$ROOT/logs" "$OUT/audit"

python scripts/build_stage66_balanced_answer_label_manifest.py \
  --input "$SOURCE" --output "$MANIFEST" --decision "$MANIFEST_DECISION" \
  --tokenizer "$MODEL"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/score_logprobs.py \
  --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
  --batch-size 1 --device-map auto --dtype float16 --strict-single-token \
  --checkpoint-every 200 --resume

if [[ "$(wc -l < "$SCORES")" -ne "$((EXPECTED_ROWS + 1))" ]]; then
  echo "incomplete score row count" >&2
  exit 2
fi

python scripts/build_stage66_balanced_answer_label_audit.py \
  --scores "$SCORES" --manifest "$MANIFEST" --manifest-decision "$MANIFEST_DECISION" \
  --output-dir "$OUT/audit" --expected-model "$MODEL"

