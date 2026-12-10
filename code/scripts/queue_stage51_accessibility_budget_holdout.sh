#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ROOT=runs/stage51_accessibility_budget_holdout_20260804
OUT=results/oral_readiness_pack_20260707/stage51_accessibility_budget_holdout_20260804
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
SOURCE=results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/stage48_crossed_pressure_source.jsonl
MANIFEST="$OUT/stage51_accessibility_budget_manifest.jsonl"
SCORES="$ROOT/stage51_accessibility_budget_scores.csv"
STATUS="$OUT/stage51_queue_status.md"

mkdir -p "$ROOT/offload" "$OUT"

if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 1440 ]]; then
  printf '# Stage-51 accessibility-budget holdout\n\n- Time: %s\n- Phase: `building_manifest`\n' "$(date -Is)" > "$STATUS"
  python scripts/build_stage51_accessibility_budget_holdout.py \
    --source "$SOURCE" \
    --output "$MANIFEST" \
    --decision "$OUT/stage51_source_decision.json" \
    --tokenizer "$MODEL"
fi

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 1441 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )) && break
    printf '# Stage-51 accessibility-budget holdout\n\n- Time: %s\n- Phase: `waiting_for_gpu`\n' "$(date -Is)" > "$STATUS"
    sleep 60
  done
  printf '# Stage-51 accessibility-budget holdout\n\n- Time: %s\n- Phase: `scoring`\n- Detail: Four frozen passive-by-embedding cells, 1440 rows.\n' "$(date -Is)" > "$STATUS"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
    python scripts/score_logprobs.py \
      --input "$MANIFEST" \
      --output "$SCORES" \
      --model "$MODEL" \
      --batch-size 1 \
      --device-map auto \
      --dtype float16 \
      --max-memory '0=12GiB,cpu=48GiB' \
      --offload-folder "$ROOT/offload" \
      --strict-single-token \
      --checkpoint-every 100 \
      --resume
fi

python scripts/build_stage51_accessibility_budget_gate.py \
  --stage50-scores runs/stage50_evidential_scope_factorial_20260804/stage50_evidential_scope_scores.csv \
  --stage51-scores "$SCORES" \
  --output-dir "$OUT/audit"

printf '# Stage-51 accessibility-budget holdout\n\n- Time: %s\n- Phase: `complete`\n' "$(date -Is)" > "$STATUS"
