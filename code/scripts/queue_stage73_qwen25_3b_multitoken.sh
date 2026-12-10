#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage73_qwen25_3b_multitoken_20261001
OUT=results/coling2027/stage73_qwen25_3b_multitoken_20261001
MODEL=/home/gbk/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1
MANIFEST=results/coling2027/multitoken_robustness_20260930/manifest/multitoken_stimuli.jsonl
MANIFEST_DECISION=results/coling2027/multitoken_robustness_20260930/manifest/multitoken_manifest_decision.json
SCORES="$ROOT/qwen25_3b_multitoken_scores.csv"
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
    "model_id": "Qwen/Qwen2.5-3B-Instruct",
    "protocol": "stage73_qwen25_3b_complete_two_token_sequence",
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

write_status preflight "Validating tokenizer identity, frozen manifest, and model shards."
python - "$MODEL" "$MANIFEST" "$MANIFEST_DECISION" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

model, manifest, decision = map(Path, sys.argv[1:])
expected_tokenizer_sha = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
actual_tokenizer_sha = hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest()
if actual_tokenizer_sha != expected_tokenizer_sha:
    raise SystemExit("Qwen2.5-3B tokenizer does not match the frozen manifest tokenizer")
index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (model / name).is_file()]
if missing:
    raise SystemExit(f"missing model weight shards: {missing}")
rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
meta = json.loads(decision.read_text(encoding="utf-8"))
if meta.get("decision") != "multitoken_manifest_ready" or meta.get("n_failures") != 0:
    raise SystemExit("Stage 73 manifest decision is not ready")
if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
    raise SystemExit("Stage 73 manifest row or ID count mismatch")
if not all(row["context_length_hit"] for row in rows):
    raise SystemExit("Stage 73 manifest contains an inexact prompt length")
if not all(set(json.loads(row["candidate_sequence_token_counts_json"]).values()) == {2} for row in rows):
    raise SystemExit("Stage 73 manifest contains a non-two-token candidate")
print(json.dumps({
    "n_rows": len(rows),
    "n_worlds": len({row["crossed_item_id"] for row in rows}),
    "weight_shards": shards,
    "tokenizer_sha256": actual_tokenizer_sha,
}, indent=2))
PY

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  write_status scoring "Scoring 720 Qwen2.5-3B rows by complete two-token autoregressive log probability."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_sequence_logprobs.py \
    --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
    --gpu-memory 12GiB --cpu-memory 26GiB --offload-folder "$ROOT/offload" \
    --checkpoint-every 20 --row-batch-size 4 --resume
fi

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  write_status incomplete "Qwen2.5-3B scoring ended without all 720 rows."
  echo "incomplete Stage 73 score row count" >&2
  exit 2
fi

write_status auditing "Applying the frozen Stage 73 source-identifiability audit."
python scripts/build_stage72_mistral_multitoken_audit.py \
  --manifest "$MANIFEST" --manifest-decision "$MANIFEST_DECISION" \
  --scores "$SCORES" --expected-model "$MODEL" --output-dir "$OUT/audit" \
  --bootstrap-seed 7301 --display-model Qwen2.5-3B-Instruct \
  --model-id Qwen/Qwen2.5-3B-Instruct --output-prefix stage73 \
  --required-phrase-profile none \
  --success-decision stage73_qwen25_3b_multitoken_measurement_gap_validated \
  --failure-decision stage73_qwen25_3b_multitoken_measurement_gap_not_validated
write_status complete "Stage 73 Qwen2.5-3B complete-sequence scoring and audit completed."
