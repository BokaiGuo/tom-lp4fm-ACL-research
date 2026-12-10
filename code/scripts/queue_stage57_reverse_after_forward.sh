#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/oral_readiness_pack_20260707/stage57_construction_transport_20260820
ROOT=runs/stage57_reverse_construction_transport_20260820
MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
STATUS="$OUT/reverse_queue_status.json"; mkdir -p "$ROOT/offload"
status(){ python - "$STATUS" "$1" "$2" <<'PY'
import datetime,json,sys
p,ph,de=sys.argv[1:]; open(p,'w').write(json.dumps({'phase':ph,'detail':de,'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
PY
}
while true; do
  phase=$(python - <<'PY'
import json
try: print(json.load(open('results/oral_readiness_pack_20260707/stage57_construction_transport_20260820/queue_status.json'))['phase'])
except Exception: print('unknown')
PY
)
  [[ "$phase" == complete ]] && break
  status waiting_for_forward "Waiting for clause-order to coreference direction; phase=${phase}."; sleep 60
done
status scoring "Running coreference to clause-order direction with checkpoint/resume."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_stage57_construction_transport.py --manifest "$OUT/stage57_reverse_construction_transport_manifest.jsonl" --model "$MODEL" --output-dir "$ROOT" --device-map auto --dtype float16 --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload" --resume
status auditing "Running reverse aligned/shuffled/wrong/random/zero gates."
python scripts/build_stage57_construction_transport_gate.py --scores "$ROOT/stage57_transport_effects.csv" --output-dir "$OUT/reverse_audit"
status complete "Reverse construction transport completed."
