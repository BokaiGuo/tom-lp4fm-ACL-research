#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage67_llama32_balanced_answer_labels_20261001
OUT=results/coling2027/stage67_llama32_balanced_answer_labels_20261001
MANIFEST=runs/stage66_balanced_answer_labels_20260930/manifest.jsonl
MANIFEST_DECISION=results/coling2027/stage66_balanced_answer_labels_20260930/manifest_decision.json
MODEL=runs/stage65_llama32_3b_cross_family_20260930/model
SCORES="$ROOT/llama32_3b_balanced_answer_label_scores.csv"
STATUS="$OUT/queue_status.json"
EXPECTED_ROWS=11520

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
    "protocol": "frozen_stage66_exact_balanced_answer_label_replication",
    "scientific_result_available": phase == "complete",
}, indent=2) + "\n", encoding="utf-8")
PY
}

write_status preflight "Checking frozen manifest, model weights, and Llama single-token answer labels."
python - "$MANIFEST" "$MANIFEST_DECISION" "$MODEL" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

manifest, decision, model = map(Path, sys.argv[1:])
meta = json.loads(decision.read_text(encoding="utf-8"))
digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
if meta.get("complete") is not True or meta.get("output_sha256") != digest:
    raise SystemExit("frozen Stage 66 manifest identity check failed")
index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (model / name).is_file()]
if missing:
    raise SystemExit(f"incomplete Llama weights: {missing}")
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
tokens = ["bin", "case", "closet", "crate", "locker", "pouch", "tray", "vase"]
counts = {token: len(tokenizer.encode(" " + token, add_special_tokens=False)) for token in tokens}
if set(counts.values()) != {1}:
    raise SystemExit(f"Llama answer labels are not all single-token: {counts}")
print(json.dumps({"manifest_sha256": digest, "answer_token_counts": counts}, indent=2))
PY

write_status scoring "Scoring 11,520 frozen balanced-label prompts on Llama-3.2-3B-Instruct."
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/score_logprobs.py \
  --input "$MANIFEST" --output "$SCORES" --model "$MODEL" \
  --batch-size 2 --device-map auto --dtype float16 \
  --max-memory '0=12GiB,cpu=26GiB' --offload-folder "$ROOT/offload" \
  --strict-single-token --checkpoint-every 100 --resume

if [[ "$(wc -l < "$SCORES")" -ne "$((EXPECTED_ROWS + 1))" ]]; then
  echo "incomplete score row count" >&2
  exit 2
fi

write_status auditing "Applying the frozen balanced-label source and topology audit."
python scripts/build_stage66_balanced_answer_label_audit.py \
  --scores "$SCORES" --manifest "$MANIFEST" \
  --manifest-decision "$MANIFEST_DECISION" --output-dir "$OUT/audit" \
  --expected-model "$MODEL" --model-label Llama-3.2-3B-Instruct \
  --decision-prefix stage67_llama32_3b_balanced_answer_label \
  --analysis-role cross_family_exact_label_balance_replication \
  --forbidden-now "Do not claim all lexical confounds are eliminated, arbitrary-vocabulary generality, internal causal source selection, or universal model-family transport."

write_status complete "Llama-3.2-3B balanced-label scoring and audit completed."
