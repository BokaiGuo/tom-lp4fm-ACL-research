#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage71_deepseek_multitoken_20261001
OUT=results/coling2027/stage71_deepseek_multitoken_20261001
MODEL=/home/gbk/code/RAG/.models/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
SOURCE=results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl
MANIFEST="$ROOT/manifest.jsonl"
MANIFEST_DECISION="$OUT/manifest_decision.json"
SCORES="$ROOT/deepseek_r1_distill_qwen_7b_multitoken_scores.csv"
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
    "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "protocol": "stage71_deepseek_complete_two_token_sequence",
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

write_status preflight "Building and validating the frozen DeepSeek-tokenized two-token manifest."
if [[ ! -s "$MANIFEST" ]] || [[ ! -s "$MANIFEST_DECISION" ]]; then
  python scripts/build_coling_multitoken_manifest.py \
    --input "$SOURCE" --output "$MANIFEST" --decision "$MANIFEST_DECISION" \
    --tokenizer "$MODEL" --worlds 20
fi

python - "$MODEL" "$MANIFEST" "$MANIFEST_DECISION" <<'PY'
import json
import sys
from pathlib import Path

model, manifest, decision = map(Path, sys.argv[1:])
index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (model / name).is_file()]
if missing:
    raise SystemExit(f"missing model weight shards: {missing}")
rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
meta = json.loads(decision.read_text(encoding="utf-8"))
if meta.get("decision") != "multitoken_manifest_ready" or meta.get("n_failures") != 0:
    raise SystemExit("Stage 71 manifest decision is not ready")
if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
    raise SystemExit("Stage 71 manifest row or ID count mismatch")
if not all(row["context_length_hit"] for row in rows):
    raise SystemExit("Stage 71 manifest contains an inexact prompt length")
if not all(set(json.loads(row["candidate_sequence_token_counts_json"]).values()) == {2} for row in rows):
    raise SystemExit("Stage 71 manifest contains a non-two-token candidate")
print(json.dumps({"n_rows": len(rows), "n_worlds": len({row["crossed_item_id"] for row in rows}), "weight_shards": shards}, indent=2))
PY

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  write_status scoring "Scoring 720 DeepSeek rows by complete two-token autoregressive log probability."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_sequence_logprobs.py \
    --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
    --gpu-memory 9GiB --cpu-memory 26GiB --offload-folder "$ROOT/offload" \
    --checkpoint-every 20 --row-batch-size 4 --resume
fi

if [[ "$(csv_rows "$SCORES")" -ne "$EXPECTED_ROWS" ]]; then
  write_status incomplete "DeepSeek scoring ended without all 720 rows."
  echo "incomplete Stage 71 score row count" >&2
  exit 2
fi

write_status auditing "Applying the frozen Stage 71 source-identifiability audit."
python scripts/build_stage71_deepseek_multitoken_audit.py \
  --manifest "$MANIFEST" --manifest-decision "$MANIFEST_DECISION" \
  --scores "$SCORES" --expected-model "$MODEL" --output-dir "$OUT/audit"
write_status complete "Stage 71 DeepSeek complete-sequence scoring and audit completed."
