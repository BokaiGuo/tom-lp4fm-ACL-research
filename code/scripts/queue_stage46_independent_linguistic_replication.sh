#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage46_independent_linguistic_20260801
OUT=results/oral_readiness_pack_20260707/stage46_independent_linguistic_20260801
SOURCE="$OUT/stage46_independent_source.jsonl"
SCORES="$ROOT/stage46_independent_linguistic_scores.csv"
STATUS="$OUT/stage46_queue_status.md"
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28

mkdir -p "$ROOT/logs" "$OUT"
if [[ ! -s "$SOURCE" ]] || [[ "$(wc -l < "$SOURCE")" -ne 80 ]]; then
  printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `selecting_independent_source`\n' "$(date -Is)" > "$STATUS"
  python scripts/build_stage46_independent_linguistic_source.py \
    --candidate-source runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl \
    --stage44-source runs/stage43_external_family_20260731/stimuli/all.jsonl \
    --output "$SOURCE" \
    --decision "$OUT/stage46_source_decision.json"
fi

MANIFEST="$OUT/manifest/stage44_linguistic_pressure_stimuli.jsonl"
if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 880 ]]; then
  printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `building_manifest`\n' "$(date -Is)" > "$STATUS"
  python scripts/build_stage44_linguistic_pressure_manifest.py \
    --stimuli-jsonls "$SOURCE" \
    --output-dir "$OUT/manifest" \
    --tokenizer "$MODEL"
fi

if [[ -s "$SCORES" ]] && [[ "$(wc -l < "$SCORES")" -eq 881 ]]; then
  printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `auditing_existing_scores`\n' "$(date -Is)" > "$STATUS"
  python scripts/build_stage45_heldout_linguistic_audit.py \
    --scores "$SCORES" \
    --output-dir "$OUT/audit" \
    --expected-parents 80 \
    --stage-name stage46
  printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `complete`\n- Detail: Item-disjoint linguistic replication scored and audited.\n' "$(date -Is)" > "$STATUS"
  exit 0
fi

printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `scoring`\n- Detail: 80 item-disjoint parents and 880 frozen linguistic arms.\n' "$(date -Is)" > "$STATUS"
while true; do
  FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
  if [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 15000 )); then
    break
  fi
  printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `waiting_for_gpu`\n- Detail: Waiting for at least 15GB free VRAM; another local workload currently owns the GPU.\n' "$(date -Is)" > "$STATUS"
  sleep 60
done
printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `scoring`\n- Detail: 80 item-disjoint parents and 880 frozen linguistic arms.\n' "$(date -Is)" > "$STATUS"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/score_logprobs.py \
  --input "$MANIFEST" \
  --output "$SCORES" \
  --model "$MODEL" \
  --batch-size 1 --device-map auto --dtype float16 --strict-single-token

python scripts/build_stage45_heldout_linguistic_audit.py \
  --scores "$SCORES" \
  --output-dir "$OUT/audit" \
  --expected-parents 80 \
  --stage-name stage46
python scripts/build_stage46_cross_pool_replication_gate.py \
  --stage44-scores runs/stage44_linguistic_smoke_20260801/stage44_linguistic_full_scores.csv \
  --stage46-scores "$SCORES" \
  --output-dir "$OUT/cross_pool_gate"
printf '# Stage-46 independent linguistic replication\n\n- Time: %s\n- Phase: `complete`\n- Detail: Item-disjoint linguistic replication scored and audited.\n' "$(date -Is)" > "$STATUS"
