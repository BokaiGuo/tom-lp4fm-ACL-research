#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage62_qwen25_3b_independent_topology_20260930
OUT=results/coling2027/stage62_qwen25_3b_scale_replication_20260930
MANIFEST=results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl
REFERENCE=runs/stage58_coling_independent_topology_20260930/stage58_independent_topology_scores.csv
SOURCE_DECISION=results/coling2027/stage58_independent_topology_20260930/stage58_source_decision.json
MODEL=/home/gbk/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1
SCORES="$ROOT/qwen25_3b_stage58_scores.csv"

mkdir -p "$ROOT/offload" "$OUT/audit"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/score_logprobs.py \
  --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
  --batch-size 2 --device-map auto --dtype float16 \
  --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload" \
  --strict-single-token --checkpoint-every 100 --resume

python scripts/build_stage62_qwen25_3b_scale_replication_audit.py \
  --scores "$SCORES" --reference "$REFERENCE" \
  --source-decision "$SOURCE_DECISION" --output-dir "$OUT/audit"

