#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage70_llama_multitoken_20261001
OUT=results/coling2027/stage70_llama_multitoken_20261001
MODEL=runs/stage65_llama32_3b_cross_family_20260930/model
MANIFEST="$ROOT/manifest.jsonl"
MANIFEST_DECISION="$OUT/manifest_decision.json"
SCORES="$ROOT/llama32_3b_multitoken_scores.csv"
SINGLE=runs/stage65_llama32_3b_cross_family_20260930/llama32_3b_stage58_scores.csv
STATUS="$OUT/queue_status.json"
EXPECTED_ROWS=720

mkdir -p "$ROOT/offload" "$OUT/audit"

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
    "model_id": "LLM-Research/Llama-3.2-3B-Instruct",
    "protocol": "stage70_llama_complete_two_token_sequence",
    "scientific_result_available": phase == "complete",
}, indent=2) + "\n", encoding="utf-8")
PY
}

csv_rows() {
  python - "$1" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file() or path.stat().st_size == 0:
    print(0)
else:
    with path.open(encoding="utf-8", newline="") as handle:
        print(sum(1 for _ in csv.DictReader(handle)))
PY
}

write_status preflight "Validating the frozen Llama-tokenized two-token manifest."
python - "$MANIFEST" "$MANIFEST_DECISION" <<'PY'
import json
import sys
from pathlib import Path

manifest, decision = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
meta = json.loads(decision.read_text(encoding="utf-8"))
if meta.get("decision") != "multitoken_manifest_ready" or meta.get("n_failures") != 0:
    raise SystemExit("Stage 70 manifest decision is not ready")
if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
    raise SystemExit("Stage 70 manifest row or ID count mismatch")
if not all(row["context_length_hit"] for row in rows):
    raise SystemExit("Stage 70 manifest contains an inexact prompt length")
if not all(set(json.loads(row["candidate_sequence_token_counts_json"]).values()) == {2} for row in rows):
    raise SystemExit("Stage 70 manifest contains a non-two-token candidate")
print(json.dumps({"n_rows": len(rows), "n_worlds": len({row["crossed_item_id"] for row in rows})}, indent=2))
PY

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  write_status scoring "Scoring 720 Llama rows by complete two-token autoregressive log probability."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_sequence_logprobs.py \
    --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
    --gpu-memory 12GiB --cpu-memory 26GiB --offload-folder "$ROOT/offload" \
    --checkpoint-every 20 --row-batch-size 1 --resume
fi

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  echo "incomplete Stage 70 score row count" >&2
  exit 2
fi

write_status auditing "Applying the frozen Stage 70 source-identifiability and interface diagnostics."
python scripts/build_stage70_llama_multitoken_audit.py \
  --manifest "$MANIFEST" --manifest-decision "$MANIFEST_DECISION" \
  --scores "$SCORES" --single-token-scores "$SINGLE" \
  --expected-model "$MODEL" --output-dir "$OUT/audit"

write_status complete "Stage 70 Llama complete-sequence scoring and audit completed."
