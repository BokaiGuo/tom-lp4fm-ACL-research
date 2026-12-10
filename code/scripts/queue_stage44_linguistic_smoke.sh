#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=runs/stage44_linguistic_smoke_20260801; SLOT="$ROOT/model_slot"; STATUS=results/oral_readiness_pack_20260707/stage44_linguistic_pressure_manifest_20260801/stage44_linguistic_smoke_queue_status.md; mkdir -p "$ROOT/logs" "$SLOT"
status(){ printf '# Stage-44 linguistic smoke queue\n\n- Time: %s\n- Phase: `%s`\n- Detail: %s\n' "$(date -Is)" "$1" "$2" > "$STATUS"; }
while systemctl --user is-active --quiet tom-stage43-external-family-persistent.service; do status waiting_for_stage43 'Waiting for Stage-43 to release GPU and disk slot.'; sleep 60; done
if ! grep -q 'Phase: `complete`' results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_20260730/stage43_external_family_queue_status.md; then status blocked 'Stage-43 ended without complete audit; fail closed.'; exit 2; fi
status downloading 'Downloading Qwen2.5-7B-Instruct for 44-row paired smoke.'
HF_HOME="$SLOT/hf" python scripts/download_hf_mirror_snapshot.py --model Qwen/Qwen2.5-7B-Instruct --mirror https://hf-mirror.com
slug=models--Qwen--Qwen2.5-7B-Instruct; commit="$(cat "$SLOT/hf/hub/$slug/refs/main")"; snap="$SLOT/hf/hub/$slug/snapshots/$commit"
if ! python -c 'import json,sys;json.load(open(sys.argv[1]))' "$snap/tokenizer.json"; then cp /home/gbk/code/RAG/.models/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/tokenizer.json "$snap/tokenizer.json"; fi
status running 'Scoring four complete parent blocks over eleven linguistic arms.'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/score_logprobs.py --input results/oral_readiness_pack_20260707/stage44_linguistic_pressure_manifest_20260801/stage44_linguistic_pressure_stimuli.jsonl --output "$ROOT/stage44_linguistic_smoke_scores.csv" --model "$snap" --batch-size 1 --device-map auto --dtype float16 --max-items 44 --strict-single-token
python scripts/build_stage44_linguistic_smoke_audit.py --scores "$ROOT/stage44_linguistic_smoke_scores.csv" --output-dir results/oral_readiness_pack_20260707/stage44_linguistic_pressure_manifest_20260801/smoke_audit
status complete 'Real paired linguistic smoke and audit completed.'
