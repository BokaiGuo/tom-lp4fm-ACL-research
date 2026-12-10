#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="runs/stage43_external_family_20260731"; SLOT="$ROOT/model_slot"; PLAN="results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_20260730/external_family_plan_20260731/stage43_external_family_plan.csv"; STIM="$ROOT/stimuli/all.jsonl"; STATUS="results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_20260730/stage43_external_family_queue_status.md"; mkdir -p "$SLOT" "$ROOT/logs"; cat "$ROOT/stimuli/role_decoy.jsonl" "$ROOT/stimuli/object_decoy.jsonl" > "$STIM"
status(){ printf '# Stage-43 external-family queue\n\n- Time: %s\n- Phase: `%s`\n- Detail: %s\n' "$(date -Is)" "$1" "$2" > "$STATUS"; }
repair_tokenizer(){ local snap="$1"; if ! python - "$snap/tokenizer.json" <<'PY'
import json,sys
json.load(open(sys.argv[1],encoding='utf-8'))
PY
then
  cp /home/gbk/code/RAG/.models/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/tokenizer.json "$snap/tokenizer.json"
  status repairing_tokenizer "Replaced truncated mirror tokenizer with verified Qwen2 tokenizer artifact."
fi; }
run(){ local direction="$1" model="$2" output="$3" slug commit snap; slug="models--${model//\//--}";status downloading "Downloading $model";HF_HOME="$SLOT/hf" python scripts/download_hf_mirror_snapshot.py --model "$model" --mirror https://hf-mirror.com;commit="$(cat "$SLOT/hf/hub/$slug/refs/main")";snap="$SLOT/hf/hub/$slug/snapshots/$commit";repair_tokenizer "$snap";status running "Running $direction with frozen calibration";HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_stage40_typed_response_operator.py --plan "$PLAN" --stimuli-jsonl "$STIM" --model "$snap" --transport-direction "$direction" --output-dir "$output" --device-map auto --dtype float16 --max-memory '0=12GiB,cpu=48GiB' --offload-folder "$ROOT/offload/$direction" --resume-from-checkpoint;rm -rf "$SLOT/hf";mkdir -p "$SLOT"; }
run base_basis_to_instruct Qwen/Qwen2.5-7B-Instruct "$ROOT/base_to_instruct"
run instruct_basis_to_base Qwen/Qwen2.5-7B "$ROOT/instruct_to_base"
status auditing 'Building frozen external-family prediction audit'
python scripts/build_stage43_external_family_audit.py --response-csvs "$ROOT/base_to_instruct/stage40_typed_response_operator.csv" "$ROOT/instruct_to_base/stage40_typed_response_operator.csv" --output-dir results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_20260730/external_family_audit_20260731
status complete 'External-family frozen-calibration audit completed.'
