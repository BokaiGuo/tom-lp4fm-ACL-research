#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage53_operator_discrimination_20260807
OUT=results/oral_readiness_pack_20260707/stage53_operator_discrimination_20260807
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
SOURCE="$OUT/stage53_crossed_source.jsonl"
MANIFEST="$OUT/stage53_ternary_operator_manifest.jsonl"
SCORES="$ROOT/stage53_ternary_operator_scores.csv"
STATUS="$OUT/queue_status.json"
mkdir -p "$ROOT/offload" "$OUT"

write_status() {
  python - "$STATUS" "$1" "$2" <<'PY'
import datetime, json, sys
path, phase, detail = sys.argv[1:]
with open(path, "w", encoding="utf-8") as handle:
    json.dump({
        "phase": phase,
        "detail": detail,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }, handle, indent=2)
    handle.write("\n")
PY
}

if [[ ! -s "$SOURCE" ]] || [[ "$(wc -l < "$SOURCE")" -ne 144 ]]; then
  write_status building_source "Generating 24 independent crossed worlds with overlap exclusion."
  python scripts/build_stage48_crossed_pressure_source.py \
    --output "$SOURCE" \
    --decision "$OUT/stage53_crossed_source_decision.json" \
    --tokenizer "$MODEL" \
    --n-items 24 \
    --seed 5301 \
    --id-prefix stage53 \
    --overlap-sources \
      results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/stage48_crossed_pressure_source.jsonl \
      results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804/stage52_crossed_source.jsonl
fi

if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 3456 ]]; then
  write_status building_manifest "Building the frozen 8-cell ternary lattice."
  python scripts/build_stage53_ternary_operator_manifest.py \
    --source "$SOURCE" \
    --output "$MANIFEST" \
    --decision "$OUT/stage53_manifest_decision.json" \
    --tokenizer "$MODEL"
fi

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 3457 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )) && break
    write_status waiting_for_gpu "Frozen 3456-row manifest ready; waiting for 13 GB free GPU memory."
    sleep 60
  done
  write_status scoring "Scoring 24 independent items with checkpoint/resume enabled."
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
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

write_status auditing "Running preregistered operator and negative-control gates."
python scripts/build_stage53_operator_discrimination_gate.py \
  --scores "$SCORES" \
  --output-dir "$OUT/audit"
write_status complete "Stage-53 ternary operator discrimination completed."
