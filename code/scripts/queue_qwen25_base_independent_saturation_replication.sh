#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/qwen25_7b_base_independent_saturation_replication_20260805
OUT=results/oral_readiness_pack_20260707/qwen25_7b_base_independent_saturation_replication_20260805
SLOT="$ROOT/model_slot"
HF_HOME="$SLOT/hf"
MODEL_ID=Qwen/Qwen2.5-7B
MODEL_ROOT="$HF_HOME/hub/models--Qwen--Qwen2.5-7B"
MANIFEST=results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804/stage52_independent_saturation_manifest.jsonl
SCORES="$ROOT/qwen25_7b_base_independent_saturation_scores.csv"
STATUS="$OUT/queue_status.json"
LOG="$ROOT/replication.log"
mkdir -p "$ROOT/offload" "$OUT" "$SLOT"

write_status() {
  python - "$STATUS" "$1" "$2" <<'PY'
import datetime, json, sys
from pathlib import Path
path, phase, detail = sys.argv[1:]
Path(path).write_text(json.dumps({
    "phase": phase, "detail": detail,
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "scientific_result_available": phase == "complete",
}, indent=2) + "\n", encoding="utf-8")
PY
}

exec > >(tee -a "$LOG") 2>&1
write_status downloading_model "Restoring Qwen/Qwen2.5-7B for the matched Base/Instruct gate."
HF_HOME="$HF_HOME" python scripts/download_hf_mirror_snapshot.py --model "$MODEL_ID" --mirror https://hf-mirror.com
COMMIT="$(cat "$MODEL_ROOT/refs/main")"
MODEL="$MODEL_ROOT/snapshots/$COMMIT"
write_status preflight "Checking model completeness and frozen protocol hashes."
python scripts/preflight_frozen_saturation_replication.py \
  --model "$MODEL" --model-id "$MODEL_ID" --replication-label qwen25_7b_base \
  --output "$OUT/preflight.json"

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 1441 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )) && break
    write_status preempting_gpu "Releasing authorized user-level GPU workloads for the matched replication."
    MIN_FREE_MB=13000 bash scripts/preempt_gpu_for_tom.sh || true
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )) && break
    write_status waiting_for_gpu "Authorized preemption ran; waiting for at least 13000 MiB free GPU memory."
    sleep 30
  done
  write_status scoring "Scoring the unchanged 1440-row manifest on Qwen2.5-7B Base."
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python scripts/score_logprobs.py --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
      --batch-size 1 --device-map auto --dtype float16 --max-memory '0=12GiB,cpu=48GiB' \
      --offload-folder "$ROOT/offload" --strict-single-token --checkpoint-every 50 --resume
fi

write_status auditing "Applying the unchanged saturation gate and matched-checkpoint claim gate."
python scripts/build_stage52_independent_saturation_gate.py --scores "$SCORES" --output-dir "$OUT/audit"
python scripts/build_instruction_tuning_saturation_claim_gate.py \
  --instruct-audit results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804/audit/stage52_independent_saturation_decision.json \
  --base-audit "$OUT/audit/stage52_independent_saturation_decision.json" \
  --qwen3-audit results/oral_readiness_pack_20260707/qwen3_8b_independent_saturation_replication_20260804/audit/stage52_independent_saturation_decision.json \
  --output "$OUT/instruction_tuning_claim_decision.json"
python scripts/build_matched_checkpoint_saturation_pack.py \
  --instruct-dir results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804/audit \
  --qwen3-dir results/oral_readiness_pack_20260707/qwen3_8b_independent_saturation_replication_20260804/audit \
  --base-dir "$OUT/audit" \
  --claim-decision "$OUT/instruction_tuning_claim_decision.json" \
  --output-dir "$OUT/submission_pack"
write_status complete "Matched Qwen2.5 Base/Instruct saturation gate completed."
