#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage69_query_aligned_control_20261001
OUT=results/coling2027/stage69_query_aligned_control_20261001
MANIFEST="$ROOT/manifest.jsonl"
MANIFEST_DECISION="$OUT/manifest_decision.json"
QWEN_MODEL=runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
LLAMA_MODEL=runs/stage65_llama32_3b_cross_family_20260930/model
QWEN_ALIGNED="$ROOT/qwen25_7b_query_aligned_scores.csv"
LLAMA_ALIGNED="$ROOT/llama32_3b_query_aligned_scores.csv"
QWEN_CONFLICT=runs/stage66_balanced_answer_labels_20260930/qwen25_7b_balanced_answer_label_scores.csv
LLAMA_CONFLICT=runs/stage67_llama32_balanced_answer_labels_20261001/llama32_3b_balanced_answer_label_scores.csv
STATUS="$OUT/queue_status.json"
EXPECTED_ROWS=11520

mkdir -p "$ROOT/qwen_offload" "$ROOT/llama_offload" "$OUT/audit"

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
    "protocol": "stage69_query_aligned_exact_balanced_control",
    "scientific_result_available": phase == "complete",
}, indent=2) + "\n", encoding="utf-8")
PY
}

write_status preflight "Validating frozen query-aligned manifest, score controls, and model tokenizers."
python - "$MANIFEST" "$MANIFEST_DECISION" "$QWEN_CONFLICT" "$LLAMA_CONFLICT" "$LLAMA_MODEL" <<'PY'
import csv
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

manifest, decision, qwen_conflict, llama_conflict, llama_model = map(Path, sys.argv[1:])
meta = json.loads(decision.read_text(encoding="utf-8"))
digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
if meta.get("complete") is not True or meta.get("output_sha256") != digest:
    raise SystemExit("Stage 69 manifest identity check failed")
if sum(1 for _ in manifest.open(encoding="utf-8")) != 11520:
    raise SystemExit("Stage 69 manifest row count failed")
for path in (qwen_conflict, llama_conflict):
    with path.open(encoding="utf-8", newline="") as handle:
        if sum(1 for _ in csv.DictReader(handle)) != 11520:
            raise SystemExit(f"incomplete conflict control: {path}")
tokenizer = AutoTokenizer.from_pretrained(llama_model, local_files_only=True, use_fast=True)
tokens = ["bin", "case", "closet", "crate", "locker", "pouch", "tray", "vase"]
counts = {token: len(tokenizer.encode(" " + token, add_special_tokens=False)) for token in tokens}
if set(counts.values()) != {1}:
    raise SystemExit(f"Llama answer labels are not all single-token: {counts}")
print(json.dumps({"manifest_sha256": digest, "llama_answer_token_counts": counts}, indent=2))
PY

if [[ ! -s "$QWEN_ALIGNED" ]] || [[ "$(wc -l < "$QWEN_ALIGNED")" -ne "$((EXPECTED_ROWS + 1))" ]]; then
  write_status scoring_qwen "Scoring 11,520 query-aligned prompts on Qwen2.5-7B-Instruct."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_logprobs.py \
    --input "$MANIFEST" --output "$QWEN_ALIGNED" --model "$QWEN_MODEL" \
    --batch-size 1 --device-map auto --dtype float16 --strict-single-token \
    --checkpoint-every 100 --resume
fi

if [[ ! -s "$LLAMA_ALIGNED" ]] || [[ "$(wc -l < "$LLAMA_ALIGNED")" -ne "$((EXPECTED_ROWS + 1))" ]]; then
  write_status scoring_llama "Scoring 11,520 query-aligned prompts on Llama-3.2-3B-Instruct."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_logprobs.py \
    --input "$MANIFEST" --output "$LLAMA_ALIGNED" --model "$LLAMA_MODEL" \
    --batch-size 2 --device-map auto --dtype float16 \
    --max-memory '0=12GiB,cpu=26GiB' --offload-folder "$ROOT/llama_offload" \
    --strict-single-token --checkpoint-every 100 --resume
fi

if [[ "$(wc -l < "$QWEN_ALIGNED")" -ne "$((EXPECTED_ROWS + 1))" ]] || \
   [[ "$(wc -l < "$LLAMA_ALIGNED")" -ne "$((EXPECTED_ROWS + 1))" ]]; then
  echo "incomplete Stage 69 score row count" >&2
  exit 2
fi

write_status auditing "Applying the frozen paired query-alignment audit."
MPLCONFIGDIR=/tmp/mpl-stage69-audit python scripts/build_stage69_query_aligned_control_audit.py \
  --manifest "$MANIFEST" --manifest-decision "$MANIFEST_DECISION" \
  --qwen-aligned "$QWEN_ALIGNED" --qwen-conflict "$QWEN_CONFLICT" \
  --llama-aligned "$LLAMA_ALIGNED" --llama-conflict "$LLAMA_CONFLICT" \
  --qwen-model "$QWEN_MODEL" --llama-model "$LLAMA_MODEL" \
  --output-dir "$OUT/audit"

write_status complete "Stage 69 query-aligned two-checkpoint control completed."
