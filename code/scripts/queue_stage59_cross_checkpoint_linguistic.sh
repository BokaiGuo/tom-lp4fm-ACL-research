#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage59_cross_checkpoint_linguistic_20260930
OUT=results/coling2027/stage59_cross_checkpoint_linguistic_20260930
MANIFEST=results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/manifest/stage44_linguistic_pressure_stimuli.jsonl
SOURCE_DECISION=results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/stage48_source_decision.json
FOCAL_MATRIX=results/oral_readiness_pack_20260707/stage48_same_item_topology_20260804/audit/stage48_same_item_topology_matrix.csv
QWEN3=runs/qwen3_8b_independent_saturation_replication_20260804/model_slot/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
QWEN25_BASE=runs/qwen25_7b_base_independent_saturation_replication_20260805/model_slot/hf/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796
STATUS="$OUT/stage59_queue_status.md"
mkdir -p "$ROOT" "$OUT"

score_one() {
  local label="$1" model="$2"
  local scores="$ROOT/${label}_stage48_scores.csv"
  local audit="$OUT/$label/audit"
  local offload="$ROOT/$label/offload"
  mkdir -p "$audit" "$offload"
  if [[ ! -s "$scores" ]] || [[ "$(wc -l < "$scores")" -ne 1981 ]]; then
    printf '# Stage 59 cross-checkpoint typed arbitration\n\n- Time: %s\n- Phase: `scoring_%s`\n- Detail: Frozen 1,980-row Stage 48 manifest.\n' "$(date -Is)" "$label" > "$STATUS"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python scripts/score_logprobs.py \
        --input "$MANIFEST" --output "$scores" --model "$model" \
        --batch-size 1 --device-map auto --dtype float16 \
        --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$offload" \
        --strict-single-token --checkpoint-every 100 --resume
  fi
  python scripts/build_stage48_same_item_topology_gate.py \
    --scores "$scores" --source-decision "$SOURCE_DECISION" --output-dir "$audit"
}

QWEN3_ARG=()
if [[ -s "$QWEN3/model-00001-of-00005.safetensors" ]]; then
  score_one qwen3 "$QWEN3"
  QWEN3_ARG=(--qwen3 "$OUT/qwen3/audit/stage48_same_item_topology_matrix.csv")
  FINAL_PHASE=complete
else
  FINAL_PHASE=partial_local_assets
fi
score_one qwen25_base "$QWEN25_BASE"

python scripts/build_stage59_cross_checkpoint_linguistic_matrix.py \
  --focal "$FOCAL_MATRIX" \
  "${QWEN3_ARG[@]}" \
  --qwen25-base "$OUT/qwen25_base/audit/stage48_same_item_topology_matrix.csv" \
  --output-dir "$OUT/audit"
printf '# Stage 59 cross-checkpoint typed arbitration\n\n- Time: %s\n- Phase: `%s`\n' "$(date -Is)" "$FINAL_PHASE" > "$STATUS"
