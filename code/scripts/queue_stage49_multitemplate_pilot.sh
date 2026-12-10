#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=runs/stage49_multitemplate_pilot_20260804
OUT=results/oral_readiness_pack_20260707/stage49_multitemplate_20260804
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
FULL="$OUT/stage49_multitemplate_full_source.jsonl"; PILOT="$OUT/stage49_multitemplate_pilot_source.jsonl"; MANIFEST="$OUT/pilot_manifest/stage44_linguistic_pressure_stimuli.jsonl"; SCORES="$ROOT/stage49_multitemplate_pilot_scores.csv"; STATUS="$OUT/stage49_queue_status.md"
mkdir -p "$ROOT/logs" "$OUT"
if [[ ! -s "$FULL" ]] || [[ "$(wc -l < "$FULL")" -ne 720 ]]; then
 printf '# Stage-49 multitemplate pilot\n\n- Time: %s\n- Phase: `building_diverse_source`\n' "$(date -Is)" > "$STATUS"
 python scripts/build_stage49_multitemplate_source.py --source results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/stage48_crossed_pressure_source.jsonl --full-output "$FULL" --pilot-output "$PILOT" --decision "$OUT/stage49_source_decision.json" --tokenizer "$MODEL" --pilot-items 12
fi
if [[ ! -s "$MANIFEST" ]] || [[ "$(wc -l < "$MANIFEST")" -ne 3168 ]]; then
 printf '# Stage-49 multitemplate pilot\n\n- Time: %s\n- Phase: `building_pilot_manifest`\n' "$(date -Is)" > "$STATUS"
 python scripts/build_stage44_linguistic_pressure_manifest.py --stimuli-jsonls "$PILOT" --output-dir "$OUT/pilot_manifest" --tokenizer "$MODEL"
fi
if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 3169 ]]; then
 while true; do FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"; [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 11000 )) && break; printf '# Stage-49 multitemplate pilot\n\n- Time: %s\n- Phase: `waiting_for_gpu`\n- Detail: Waiting for 11GB free VRAM; scoring uses a 10GiB Accelerate cap with CPU offload.\n' "$(date -Is)" > "$STATUS"; sleep 60; done
 printf '# Stage-49 multitemplate pilot\n\n- Time: %s\n- Phase: `scoring`\n- Detail: 12 items, four templates, 288 parents, 3168 linguistic rows.\n' "$(date -Is)" > "$STATUS"
 mkdir -p "$ROOT/offload"
 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/score_logprobs.py --input "$MANIFEST" --output "$SCORES" --model "$MODEL" --batch-size 1 --device-map auto --dtype float16 --max-memory '0=10GiB,cpu=48GiB' --offload-folder "$ROOT/offload" --strict-single-token --checkpoint-every 100 --resume
fi
python scripts/build_stage49_template_diversity_gate.py --scores "$SCORES" --output-dir "$OUT/pilot_audit" --evaluation-scope pilot
printf '# Stage-49 multitemplate pilot\n\n- Time: %s\n- Phase: `complete`\n' "$(date -Is)" > "$STATUS"
