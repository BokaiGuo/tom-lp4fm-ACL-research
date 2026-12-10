#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/qwen3_8b_independent_saturation_replication_20260804
OUT=results/oral_readiness_pack_20260707/qwen3_8b_independent_saturation_replication_20260804
SLOT="$ROOT/model_slot"
HF_HOME="$SLOT/hf"
MODEL_ID=Qwen/Qwen3-8B
MODEL_ROOT="$HF_HOME/hub/models--Qwen--Qwen3-8B"
MANIFEST=results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804/stage52_independent_saturation_manifest.jsonl
SCORES="$ROOT/qwen3_8b_independent_saturation_scores.csv"
STATUS="$OUT/queue_status.json"
LOG="$ROOT/replication.log"
mkdir -p "$ROOT/offload" "$OUT" "$SLOT"

write_status() {
  local phase="$1" detail="$2"
  python - "$STATUS" "$phase" "$detail" <<'PY'
import datetime, json, sys
from pathlib import Path
path, phase, detail = sys.argv[1:]
payload = {
    "phase": phase,
    "detail": detail,
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "scientific_result_available": phase == "complete",
}
Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
}

exec > >(tee -a "$LOG") 2>&1
write_status downloading_model "Restoring the exact Qwen/Qwen3-8B main snapshot from hf-mirror."
HF_HOME="$HF_HOME" python scripts/download_hf_mirror_snapshot.py \
  --model "$MODEL_ID" --mirror https://hf-mirror.com

COMMIT="$(cat "$MODEL_ROOT/refs/main")"
MODEL="$MODEL_ROOT/snapshots/$COMMIT"
write_status preflight "Checking model shards and frozen protocol hashes."
python scripts/preflight_qwen3_independent_saturation_replication.py \
  --model "$MODEL" --output "$OUT/preflight.json"

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 1441 ]]; then
  while true; do
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    if [[ "$FREE_MB" =~ ^[0-9]+$ ]] && (( FREE_MB >= 13000 )); then
      break
    fi
    write_status waiting_for_gpu "Model is complete; waiting for at least 13000 MiB free GPU memory before frozen scoring."
    sleep 60
  done
  write_status scoring "Scoring the unchanged 1440-row Stage-52 manifest on Qwen3-8B."
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python scripts/score_logprobs.py \
      --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
      --batch-size 1 --device-map auto --dtype float16 \
      --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload" \
      --strict-single-token --checkpoint-every 50 --resume
fi

write_status auditing "Applying the unchanged Stage-52 statistical gate."
python scripts/build_stage52_independent_saturation_gate.py \
  --scores "$SCORES" --output-dir "$OUT/audit"
python scripts/build_qwen3_independent_saturation_claim_gate.py \
  --audit "$OUT/audit/stage52_independent_saturation_decision.json" \
  --output "$OUT/cross_checkpoint_claim_decision.json"
write_status complete "Frozen Qwen3-8B replication and claim gate completed."
