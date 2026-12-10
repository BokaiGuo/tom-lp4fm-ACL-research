#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage54_factor_substitution_20260807
OUT=results/oral_readiness_pack_20260707/stage54_factor_substitution_20260807
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
SOURCE=results/oral_readiness_pack_20260707/stage53_operator_discrimination_20260807/stage53_crossed_source.jsonl
MANIFEST="$OUT/stage54_factor_substitution_manifest.jsonl"
SCORES="$ROOT/stage54_factor_substitution_scores.csv"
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

if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 3456 ]]; then
  write_status building_manifest "Building the frozen coreference factor-substitution lattice."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/build_stage54_coreference_operator_manifest.py \
    --source "$SOURCE" \
    --output "$MANIFEST" \
    --decision "$OUT/stage54_manifest_decision.json" \
    --tokenizer "$MODEL"
fi

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 3457 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )) && break
    write_status waiting_for_gpu "Frozen 3456-row Stage-54 manifest ready; waiting for 13 GB free GPU memory."
    sleep 60
  done
  write_status scoring "Scoring the factor-substitution replication with checkpoint/resume enabled."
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

write_status auditing "Testing topology localization, item matching, and factor relevance gates."
python scripts/build_stage54_factor_substitution_gate.py \
  --scores "$SCORES" \
  --output-dir "$OUT/audit"
write_status complete "Stage-54 factor-substitution replication completed."
