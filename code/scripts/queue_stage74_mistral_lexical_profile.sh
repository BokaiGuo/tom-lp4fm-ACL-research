#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage74_mistral_lexical_profile_20261001
OUT=results/coling2027/stage74_mistral_lexical_profile_20261001
MODEL=runs/stage64_mistral7b_independent_topology_20260930/model
SOURCE=results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl
MANIFEST="$ROOT/manifest.jsonl"
MANIFEST_DECISION="$OUT/manifest_decision.json"
SCORES="$ROOT/mistral7b_lexical_b_scores.csv"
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
    "model_id": "LLM-Research/Mistral-7B-Instruct-v0.3",
    "protocol": "stage74_mistral_second_lexical_profile",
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

write_status preflight "Building and validating the frozen second Mistral lexical profile."
if [[ ! -s "$MANIFEST" ]] || [[ ! -s "$MANIFEST_DECISION" ]]; then
  python scripts/build_coling_multitoken_manifest.py \
    --input "$SOURCE" --output "$MANIFEST" --decision "$MANIFEST_DECISION" \
    --tokenizer "$MODEL" --worlds 20 --phrase-profile mistral_v03_lexical_b
fi

python - "$MANIFEST" "$MANIFEST_DECISION" <<'PY'
import json
import sys
from pathlib import Path

manifest, decision = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
meta = json.loads(decision.read_text(encoding="utf-8"))
if (meta.get("decision") != "multitoken_manifest_ready"
        or meta.get("n_failures") != 0
        or meta.get("phrase_profile") != "mistral_v03_lexical_b"):
    raise SystemExit("Stage 74 manifest decision is not ready")
if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
    raise SystemExit("Stage 74 manifest row or ID count mismatch")
if not all(row["context_length_hit"] for row in rows):
    raise SystemExit("Stage 74 manifest contains an inexact prompt length")
if not all(set(json.loads(row["candidate_sequence_token_counts_json"]).values()) == {2} for row in rows):
    raise SystemExit("Stage 74 manifest contains a non-two-token candidate")
print(json.dumps({"n_rows": len(rows), "n_worlds": len({row["crossed_item_id"] for row in rows})}, indent=2))
PY

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  write_status scoring "Scoring 720 rows for the second Mistral lexical profile."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_sequence_logprobs.py \
    --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
    --gpu-memory 9GiB --cpu-memory 26GiB --offload-folder "$ROOT/offload" \
    --checkpoint-every 20 --row-batch-size 3 --resume
fi

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  write_status incomplete "Stage 74 scoring ended without all 720 rows."
  exit 2
fi

write_status auditing "Applying the frozen Stage 74 replication and paired lexical-profile audits."
python scripts/build_stage72_mistral_multitoken_audit.py \
  --manifest "$MANIFEST" --manifest-decision "$MANIFEST_DECISION" \
  --scores "$SCORES" --expected-model "$MODEL" --output-dir "$OUT/audit" \
  --bootstrap-seed 7401 --output-prefix stage74 \
  --required-phrase-profile mistral_v03_lexical_b \
  --success-decision stage74_mistral_second_profile_measurement_gap_validated \
  --failure-decision stage74_mistral_second_profile_measurement_gap_not_validated
python scripts/build_stage74_mistral_lexical_profile_comparison.py \
  --profile-a-manifest runs/stage72_mistral_multitoken_20261001/manifest.jsonl \
  --profile-a-scores runs/stage72_mistral_multitoken_20261001/mistral7b_instruct_v03_multitoken_scores.csv \
  --profile-a-decision results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_decision.json \
  --profile-b-manifest "$MANIFEST" --profile-b-scores "$SCORES" \
  --profile-b-decision "$OUT/audit/stage74_decision.json" --output-dir "$OUT/audit"
write_status complete "Stage 74 second Mistral lexical profile and paired audit completed."
