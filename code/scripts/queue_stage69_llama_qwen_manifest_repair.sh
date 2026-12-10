#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage69_query_aligned_control_20261001
OUT=results/coling2027/stage69_query_aligned_control_20261001
MANIFEST="$ROOT/manifest_qwen_frozen.jsonl"
MANIFEST_DECISION="$OUT/manifest_qwen_frozen_decision.json"
QWEN_MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
LLAMA_MODEL=runs/stage65_llama32_3b_cross_family_20260930/model
QWEN_ALIGNED="$ROOT/qwen25_7b_query_aligned_scores.csv"
LLAMA_ALIGNED="$ROOT/llama32_3b_query_aligned_qwen_manifest_scores.csv"
QWEN_CONFLICT=runs/stage66_balanced_answer_labels_20260930/qwen25_7b_balanced_answer_label_scores.csv
LLAMA_CONFLICT=runs/stage67_llama32_balanced_answer_labels_20261001/llama32_3b_balanced_answer_label_scores.csv
STATUS="$OUT/repair_queue_status.json"
AUDIT="$OUT/audit_qwen_frozen_manifest"
EXPECTED_ROWS=11520
EXPECTED_MANIFEST_SHA256=69fd31ca0c3e48cb672c0f4d7815d505ad9e225c77c01cdc7d0243c87ed9bc7e

mkdir -p "$ROOT/llama_qwen_manifest_offload" "$AUDIT"

write_status() {
  local phase="$1" detail="$2"
  python - "$STATUS" "$phase" "$detail" <<'PY'
import datetime
import json
import sys
from pathlib import Path

path, phase, detail = sys.argv[1:]
Path(path).write_text(json.dumps({
    "phase": phase,
    "detail": detail,
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "protocol": "stage69_qwen_frozen_manifest_llama_repair",
    "scientific_result_available": phase == "complete",
}, indent=2) + "\n", encoding="utf-8")
PY
}

write_status preflight "Validating the reconstructed Qwen-frozen manifest and Qwen score identity."
python - "$MANIFEST" "$MANIFEST_DECISION" "$QWEN_ALIGNED" "$EXPECTED_MANIFEST_SHA256" <<'PY'
import csv
import hashlib
import json
import sys
from pathlib import Path

manifest_path, decision_path, qwen_path = map(Path, sys.argv[1:4])
expected_digest = sys.argv[4]
digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
decision = json.loads(decision_path.read_text(encoding="utf-8"))
if digest != expected_digest:
    raise SystemExit(f"Qwen-frozen manifest hash mismatch: {digest}")
if decision.get("complete") is not True or decision.get("output_sha256") != digest:
    raise SystemExit("Qwen-frozen manifest decision mismatch")
manifest = {
    row["stimulus_id"]: hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()[:16]
    for row in (
        json.loads(line) for line in manifest_path.open(encoding="utf-8") if line.strip()
    )
}
with qwen_path.open(encoding="utf-8", newline="") as handle:
    qwen = {row["stimulus_id"]: row["prompt_sha256"] for row in csv.DictReader(handle)}
if len(manifest) != 11520 or set(manifest) != set(qwen):
    raise SystemExit("Qwen-frozen manifest/Qwen score IDs do not align")
if any(manifest[item] != qwen[item] for item in manifest):
    raise SystemExit("Qwen score prompt hashes do not match reconstructed frozen manifest")
print(json.dumps({"manifest_sha256": digest, "qwen_prompt_hash_matches": len(manifest)}, indent=2))
PY

if [[ ! -s "$LLAMA_ALIGNED" ]] || [[ "$(wc -l < "$LLAMA_ALIGNED")" -ne "$((EXPECTED_ROWS + 1))" ]]; then
  write_status scoring_llama "Rescoring Llama-3.2-3B on the exact manifest used by Qwen."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_logprobs.py \
    --input "$MANIFEST" --output "$LLAMA_ALIGNED" --model "$LLAMA_MODEL" \
    --batch-size 2 --device-map auto --dtype float16 \
    --max-memory '0=12GiB,cpu=26GiB' \
    --offload-folder "$ROOT/llama_qwen_manifest_offload" \
    --strict-single-token --checkpoint-every 100 --resume
fi

if [[ "$(wc -l < "$LLAMA_ALIGNED")" -ne "$((EXPECTED_ROWS + 1))" ]]; then
  echo "incomplete repaired Llama score row count" >&2
  exit 2
fi

write_status auditing "Applying the frozen paired audit to prompt-identical Qwen and Llama scores."
MPLCONFIGDIR=/tmp/mpl-stage69-qwen-frozen-audit \
python scripts/build_stage69_query_aligned_control_audit.py \
  --manifest "$MANIFEST" --manifest-decision "$MANIFEST_DECISION" \
  --qwen-aligned "$QWEN_ALIGNED" --qwen-conflict "$QWEN_CONFLICT" \
  --llama-aligned "$LLAMA_ALIGNED" --llama-conflict "$LLAMA_CONFLICT" \
  --qwen-model "$QWEN_MODEL" --llama-model "$LLAMA_MODEL" \
  --output-dir "$AUDIT"

write_status complete "Stage 69 completed on a prompt-identical two-checkpoint manifest."
