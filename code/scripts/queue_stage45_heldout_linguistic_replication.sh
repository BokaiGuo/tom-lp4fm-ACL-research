#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage45_heldout_linguistic_20260801
MANIFEST=results/oral_readiness_pack_20260707/stage45_heldout_linguistic_manifest_20260801
SCORES="$ROOT/stage45_heldout_linguistic_scores.csv"
STATUS="$MANIFEST/stage45_queue_status.md"
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28

mkdir -p "$ROOT/logs" "$MANIFEST"
printf '# Stage-45 held-out linguistic replication queue\n\n- Time: %s\n- Phase: `building_manifest`\n' "$(date -Is)" > "$STATUS"
python scripts/build_stage44_linguistic_pressure_manifest.py \
  --stimuli-jsonls runs/stage43_external_family_20260731/stimuli/all.jsonl \
  --output-dir "$MANIFEST" \
  --tokenizer "$MODEL"

printf '# Stage-45 held-out linguistic replication queue\n\n- Time: %s\n- Phase: `scoring`\n- Detail: 80 held-out pressure-family parents, 880 exact-length rows.\n' "$(date -Is)" > "$STATUS"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/score_logprobs.py \
  --input "$MANIFEST/stage44_linguistic_pressure_stimuli.jsonl" \
  --output "$SCORES" \
  --model "$MODEL" \
  --batch-size 1 --device-map auto --dtype float16 --strict-single-token

python scripts/build_stage45_heldout_linguistic_audit.py \
  --scores "$SCORES" \
  --output-dir "$MANIFEST/audit" \
  --expected-parents 80
printf '# Stage-45 held-out linguistic replication queue\n\n- Time: %s\n- Phase: `complete`\n- Detail: Held-out role_decoy/object_decoy linguistic replication audited.\n' "$(date -Is)" > "$STATUS"
