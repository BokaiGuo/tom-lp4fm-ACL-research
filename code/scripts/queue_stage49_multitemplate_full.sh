#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ROOT=runs/stage49_multitemplate_full_20260804
OUT=results/oral_readiness_pack_20260707/stage49_multitemplate_20260804
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
PILOT_DECISION="$OUT/pilot_audit/stage49_template_diversity_decision.json"
SOURCE="$OUT/stage49_multitemplate_full_source.jsonl"
MANIFEST="$OUT/full_manifest/stage44_linguistic_pressure_stimuli.jsonl"
SCORES="$ROOT/stage49_multitemplate_full_scores.csv"
STATUS="$OUT/stage49_full_queue_status.md"

mkdir -p "$ROOT/logs" "$OUT"

if [[ ! -s "$PILOT_DECISION" ]]; then
  printf '# Stage-49 full multitemplate matrix\n\n- Time: %s\n- Phase: `blocked`\n- Detail: Pilot decision is missing.\n' "$(date -Is)" > "$STATUS"
  exit 1
fi

PILOT_STATE="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["decision"])' "$PILOT_DECISION")"
if [[ "$PILOT_STATE" != stage49_template_diverse_topology_pilot_promoted ]]; then
  printf '# Stage-49 full multitemplate matrix\n\n- Time: %s\n- Phase: `not_released`\n- Detail: Pilot gate did not promote; localize template-sensitive axes before full scoring.\n' "$(date -Is)" > "$STATUS"
  exit 0
fi

if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 7920 ]]; then
  printf '# Stage-49 full multitemplate matrix\n\n- Time: %s\n- Phase: `building_full_manifest`\n- Detail: 30 items, four templates, 720 parents, 7920 linguistic rows.\n' "$(date -Is)" > "$STATUS"
  python scripts/build_stage44_linguistic_pressure_manifest.py \
    --stimuli-jsonls "$SOURCE" \
    --output-dir "$OUT/full_manifest" \
    --tokenizer "$MODEL"
fi

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 7921 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 11000 )) && break
    printf '# Stage-49 full multitemplate matrix\n\n- Time: %s\n- Phase: `waiting_for_gpu`\n- Detail: Waiting for 11GB free VRAM; scoring uses a 10GiB Accelerate cap with CPU offload.\n' "$(date -Is)" > "$STATUS"
    sleep 60
  done
  printf '# Stage-49 full multitemplate matrix\n\n- Time: %s\n- Phase: `scoring`\n- Detail: 30 items, four templates, 720 parents, 7920 linguistic rows.\n' "$(date -Is)" > "$STATUS"
  mkdir -p "$ROOT/offload"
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
      --max-memory '0=10GiB,cpu=48GiB' \
      --offload-folder "$ROOT/offload" \
      --strict-single-token \
      --checkpoint-every 100 \
      --resume
fi

python scripts/build_stage49_template_diversity_gate.py \
  --scores "$SCORES" \
  --output-dir "$OUT/full_audit" \
  --evaluation-scope full

printf '# Stage-49 full multitemplate matrix\n\n- Time: %s\n- Phase: `complete`\n' "$(date -Is)" > "$STATUS"
