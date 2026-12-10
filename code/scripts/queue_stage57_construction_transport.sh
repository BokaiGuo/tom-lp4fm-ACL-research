#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=runs/stage57_construction_transport_20260820
OUT=results/oral_readiness_pack_20260707/stage57_construction_transport_20260820
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
MANIFEST="$OUT/stage57_construction_transport_manifest.jsonl"
SCORES="$ROOT/stage57_transport_effects.csv"
STATUS="$OUT/queue_status.json"
mkdir -p "$ROOT/offload" "$OUT"
status(){ python - "$STATUS" "$1" "$2" <<'PY'
import datetime,json,sys
p,ph,de=sys.argv[1:]
open(p,'w').write(json.dumps({'phase':ph,'detail':de,'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
PY
}
if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 4321 ]]; then
  status scoring "Running 288 independent construction transport groups with checkpoint/resume."
  while true; do free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ' || true); [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 13000 )) && break; status waiting_for_gpu "Waiting for 13GB free GPU; free=${free}MiB."; sleep 60; done
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_stage57_construction_transport.py --manifest "$MANIFEST" --model "$MODEL" --output-dir "$ROOT" --device-map auto --dtype float16 --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload" --resume
fi
status auditing "Running aligned/shuffled/wrong/random/zero transport gates."
python scripts/build_stage57_construction_transport_gate.py --scores "$SCORES" --output-dir "$OUT/audit"
status complete "Stage-57 construction-specific activation transport completed."
