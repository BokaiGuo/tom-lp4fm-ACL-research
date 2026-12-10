#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/llama31_8b_instruct_independent_saturation_replication_20260807
MODEL_DIR="$ROOT/model"
OUT=results/oral_readiness_pack_20260707/llama31_8b_instruct_independent_saturation_replication_20260807
MANIFEST=results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804/stage52_independent_saturation_manifest.jsonl
SCORES="$ROOT/llama31_8b_instruct_independent_saturation_scores.csv"
STATUS="$OUT/queue_status.json"
LOG="$ROOT/replication.log"
MODEL_ID=LLM-Research/Meta-Llama-3.1-8B-Instruct

mkdir -p "$ROOT/offload" "$OUT" "$MODEL_DIR"

write_status() {
  local phase="$1" detail="$2"
  python - "$STATUS" "$phase" "$detail" <<'PY'
import datetime, json, sys
from pathlib import Path
path, phase, detail = sys.argv[1:]
Path(path).write_text(json.dumps({
    "phase": phase,
    "detail": detail,
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "model_id": "LLM-Research/Meta-Llama-3.1-8B-Instruct",
    "protocol": "exact_stage52_manifest_scorer_and_audit_reuse",
    "scientific_result_available": phase == "complete",
}, indent=2) + "\n", encoding="utf-8")
PY
}

exec > >(tee -a "$LOG") 2>&1
write_status downloading_model "Downloading the public ModelScope Llama-3.1-8B-Instruct mirror; HF official endpoint is gated."
modelscope download --model "$MODEL_ID" --revision master --local_dir "$MODEL_DIR" --exclude 'original/*' --max-workers 2

write_status preflight "Checking complete weights, tokenizer audit, and frozen Stage-52 hashes."
python scripts/preflight_frozen_saturation_replication.py \
  --model "$MODEL_DIR" --model-id "$MODEL_ID" \
  --replication-label llama31_8b_instruct --output "$OUT/preflight.json"

if [[ ! -s "$ROOT/tokenization_audit.json" ]]; then
  write_status blocked "Tokenizer audit artifact is missing; refusing to score without strict-single-token verification."
  exit 2
fi
python - "$ROOT/tokenization_audit.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("bad_count") != 0 or data.get("rows") != 1440:
    raise SystemExit("Llama tokenization audit did not pass 1440-row zero-bad gate")
PY

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 1441 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    if [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )); then
      break
    fi
    write_status waiting_for_gpu "Weights are complete; waiting for at least 13000 MiB free GPU memory."
    sleep 60
  done
  write_status scoring "Scoring the unchanged 1440-row Stage-52 manifest on Llama-3.1-8B-Instruct."
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    python scripts/score_logprobs.py \
      --input "$MANIFEST" --output "$SCORES" --model "$MODEL_DIR" \
      --batch-size 1 --device-map auto --dtype float16 \
      --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload" \
      --strict-single-token --checkpoint-every 50 --resume
fi

write_status auditing "Applying the unchanged Stage-52 statistical gate; no refit and no gate change."
python scripts/build_stage52_independent_saturation_gate.py \
  --scores "$SCORES" --output-dir "$OUT/audit"
write_status complete "Frozen Llama-3.1-8B-Instruct replication and audit completed."
