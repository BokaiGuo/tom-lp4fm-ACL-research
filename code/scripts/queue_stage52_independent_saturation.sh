#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage52_independent_saturation_20260804
OUT=results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
SOURCE="$OUT/stage52_crossed_source.jsonl"
MANIFEST="$OUT/stage52_independent_saturation_manifest.jsonl"
SCORES="$ROOT/stage52_independent_saturation_scores.csv"
STATUS="$OUT/stage52_queue_status.md"
mkdir -p "$ROOT/offload" "$OUT"

if [[ ! -s "$SOURCE" ]] || [[ "$(wc -l < "$SOURCE")" -ne 120 ]]; then
  printf '# Stage-52 independent saturation confirmation\n\n- Phase: `building_independent_source`\n' > "$STATUS"
  python scripts/build_stage48_crossed_pressure_source.py \
    --output "$SOURCE" \
    --decision "$OUT/stage52_crossed_source_decision.json" \
    --tokenizer "$MODEL" \
    --n-items 20 \
    --seed 5201 \
    --id-prefix stage52 \
    --overlap-sources results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/stage48_crossed_pressure_source.jsonl
fi
if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 1440 ]]; then
  printf '# Stage-52 independent saturation confirmation\n\n- Phase: `building_manifest`\n' > "$STATUS"
  python scripts/build_stage52_independent_saturation_manifest.py --source "$SOURCE" --output "$MANIFEST" --decision "$OUT/stage52_manifest_decision.json" --tokenizer "$MODEL"
fi
if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 1441 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )) && break
    printf '# Stage-52 independent saturation confirmation\n\n- Phase: `waiting_for_gpu`\n' > "$STATUS"; sleep 60
  done
  printf '# Stage-52 independent saturation confirmation\n\n- Phase: `scoring`\n- Detail: 20 independent items, six forms, 1440 rows.\n' > "$STATUS"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python scripts/score_logprobs.py --input "$MANIFEST" --output "$SCORES" --model "$MODEL" --batch-size 1 --device-map auto --dtype float16 --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload" --strict-single-token --checkpoint-every 100 --resume
fi
python scripts/build_stage52_independent_saturation_gate.py --scores "$SCORES" --output-dir "$OUT/audit"
printf '# Stage-52 independent saturation confirmation\n\n- Phase: `complete`\n' > "$STATUS"
