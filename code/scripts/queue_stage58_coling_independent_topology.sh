#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage58_coling_independent_topology_20260930
OUT=results/coling2027/stage58_independent_topology_20260930
SOURCE="$OUT/stage58_crossed_pressure_source.jsonl"
MANIFEST="$OUT/manifest/stage44_linguistic_pressure_stimuli.jsonl"
SCORES="$ROOT/stage58_independent_topology_scores.csv"
STATUS="$OUT/stage58_queue_status.md"
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
mkdir -p "$ROOT/logs" "$OUT"

if [[ ! -s "$SOURCE" ]] || [[ "$(wc -l < "$SOURCE")" -ne 240 ]]; then
  printf '# Stage 58 COLING independent typed-topology replication\n\n- Time: %s\n- Phase: `building_independent_source`\n' "$(date -Is)" > "$STATUS"
  python scripts/build_stage48_crossed_pressure_source.py \
    --output "$SOURCE" --decision "$OUT/stage58_source_decision.json" \
    --tokenizer "$MODEL" --n-items 40 --seed 5801 --id-prefix stage58 --stage-name stage58 \
    --overlap-sources runs/stage43_external_family_20260731/stimuli/all.jsonl \
      runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl \
      results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/stage48_crossed_pressure_source.jsonl
fi

if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 2640 ]]; then
  printf '# Stage 58 COLING independent typed-topology replication\n\n- Time: %s\n- Phase: `building_manifest`\n' "$(date -Is)" > "$STATUS"
  python scripts/build_stage44_linguistic_pressure_manifest.py \
    --stimuli-jsonls "$SOURCE" --output-dir "$OUT/manifest" --tokenizer "$MODEL"
fi

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 2641 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    if [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 14500 )); then break; fi
    printf '# Stage 58 COLING independent typed-topology replication\n\n- Time: %s\n- Phase: `waiting_for_gpu`\n' "$(date -Is)" > "$STATUS"
    sleep 60
  done
  printf '# Stage 58 COLING independent typed-topology replication\n\n- Time: %s\n- Phase: `scoring`\n- Detail: 40 new worlds, three typed topologies, two lengths, three preregistered language axes.\n' "$(date -Is)" > "$STATUS"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/score_logprobs.py \
    --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
    --batch-size 1 --device-map auto --dtype float16 --strict-single-token \
    --checkpoint-every 200 --resume
fi

printf '# Stage 58 COLING independent typed-topology replication\n\n- Time: %s\n- Phase: `auditing`\n' "$(date -Is)" > "$STATUS"
python scripts/build_stage58_independent_topology_audit.py \
  --scores "$SCORES" --source-decision "$OUT/stage58_source_decision.json" \
  --output-dir "$OUT/audit" --expected-items 40
printf '# Stage 58 COLING independent typed-topology replication\n\n- Time: %s\n- Phase: `complete`\n' "$(date -Is)" > "$STATUS"
