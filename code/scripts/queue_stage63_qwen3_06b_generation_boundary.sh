#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage63_qwen3_06b_independent_topology_20260930
OUT=results/coling2027/stage63_qwen3_06b_generation_boundary_20260930
MANIFEST=results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl
REFERENCE=runs/stage58_coling_independent_topology_20260930/stage58_independent_topology_scores.csv
QWEN25_3B_REFERENCE=runs/stage62_qwen25_3b_independent_topology_20260930/qwen25_3b_stage58_scores.csv
SOURCE_DECISION=results/coling2027/stage58_independent_topology_20260930/stage58_source_decision.json
MODEL=/home/gbk/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
SCORES="$ROOT/qwen3_06b_stage58_scores.csv"

mkdir -p "$ROOT" "$OUT/audit"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/score_logprobs.py \
  --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
  --batch-size 8 --device cuda --dtype float16 --strict-single-token \
  --checkpoint-every 100 --resume

python scripts/build_stage63_qwen3_06b_generation_boundary_audit.py \
  --scores "$SCORES" --reference "$REFERENCE" \
  --qwen25-3b-reference "$QWEN25_3B_REFERENCE" \
  --source-decision "$SOURCE_DECISION" --output-dir "$OUT/audit"

