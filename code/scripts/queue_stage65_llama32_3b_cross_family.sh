#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=runs/stage65_llama32_3b_cross_family_20260930
OUT=results/coling2027/stage65_llama32_3b_cross_family_20260930
MODEL="$ROOT/model"
MANIFEST=results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl
QWEN3B=runs/stage62_qwen25_3b_independent_topology_20260930/qwen25_3b_stage58_scores.csv
SOURCE_DECISION=results/coling2027/stage58_independent_topology_20260930/stage58_source_decision.json
PREFLIGHT="$OUT/original_stage58_tokenizer_preflight.json"
SCORES="$ROOT/llama32_3b_stage58_scores.csv"
STATUS="$OUT/queue_status.json"
EXPECTED_MODEL=runs/stage65_llama32_3b_cross_family_20260930/model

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
    "protocol": "frozen_stage58_manifest_single_primary_description_order_gate",
    "scientific_result_available": phase == "complete",
}, indent=2) + "\n", encoding="utf-8")
PY
}

write_status preflight "Checking tokenizer gate and complete weight shards."
python - "$MODEL" "$PREFLIGHT" <<'PY'
import json
import sys
from pathlib import Path

model, preflight = map(Path, sys.argv[1:])
ready = json.loads(preflight.read_text(encoding="utf-8"))
if ready.get("ready_for_weight_download_and_scoring") is not True:
    raise SystemExit("tokenizer preflight did not pass")
index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (model / name).is_file()]
actual = sum((model / name).stat().st_size for name in shards if (model / name).is_file())
expected = int(index["metadata"]["total_size"])
header_overhead = actual - expected
if missing or actual < expected or header_overhead > 10 * 1024 * 1024:
    raise SystemExit(f"incomplete weights: missing={missing}, bytes={actual}/{expected}")
print(json.dumps({
    "shards": shards,
    "tensor_payload_bytes": expected,
    "weight_file_bytes": actual,
    "safetensors_header_overhead_bytes": header_overhead,
}, indent=2))
PY

if [[ ! -s "$SCORES" ]] || [[ "$(wc -l < "$SCORES")" -ne 2641 ]]; then
  write_status scoring "Scoring 2,640 frozen rows on Llama-3.2-3B-Instruct."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/score_logprobs.py \
    --input "$MANIFEST" --output "$SCORES" --model "$EXPECTED_MODEL" \
    --batch-size 2 --device-map auto --dtype float16 \
    --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload" \
    --strict-single-token --checkpoint-every 100 --resume
fi

write_status auditing "Applying the frozen one-axis cross-family gate and paired 3B comparison."
python scripts/build_stage65_llama32_cross_family_audit.py \
  --llama-scores "$SCORES" --qwen3b-scores "$QWEN3B" \
  --expected-model "$EXPECTED_MODEL" \
  --expected-model-id LLM-Research/Llama-3.2-3B-Instruct \
  --source-decision "$SOURCE_DECISION" --tokenizer-preflight "$PREFLIGHT" \
  --output-dir "$OUT/audit"
python scripts/build_stage65_llama32_source_identifiability.py \
  --scores "$SCORES" --expected-model "$EXPECTED_MODEL" \
  --output-dir "$OUT/source_identifiability"
write_status complete "Llama-3.2-3B cross-family scoring and audit completed."
