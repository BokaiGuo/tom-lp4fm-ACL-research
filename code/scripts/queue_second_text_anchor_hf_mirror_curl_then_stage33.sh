#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
ANCHOR_LABEL="${ANCHOR_LABEL:-deepseek_r1_distill_qwen_7b}"
FILENAME="${FILENAME:-model-00001-of-000002.safetensors}"
MIRROR_BASE="${MIRROR_BASE:-https://hf-mirror.com}"
RUN_DIR="${RUN_DIR:-runs/download_second_text_anchor_deepseek_hf_mirror_curl_$(date +%Y%m%d_%H%M%S)}"
STAGE33_RUN_DIR="${STAGE33_RUN_DIR:-runs/stage33_high_capacity_anchor_deepseek_hf_mirror_curl_$(date +%Y%m%d_%H%M%S)}"
CURL_RETRY="${CURL_RETRY:-200}"
CURL_RETRY_DELAY="${CURL_RETRY_DELAY:-10}"
MAX_DOWNLOAD_ATTEMPTS="${MAX_DOWNLOAD_ATTEMPTS:-200}"
RESUME_SLEEP_SECONDS="${RESUME_SLEEP_SECONDS:-15}"

mkdir -p "$RUN_DIR"

cache_root="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
cache_dir="$cache_root/models--${MODEL//\//--}"
ref_file="$cache_dir/refs/main"
if [ ! -f "$ref_file" ]; then
  echo "missing HF cache ref: $ref_file" >&2
  exit 2
fi
commit="$(cat "$ref_file")"
snapshot_dir="$cache_dir/snapshots/$commit"
mkdir -p "$snapshot_dir"

url="$MIRROR_BASE/$MODEL/resolve/main/$FILENAME"
final_path="$snapshot_dir/$FILENAME"
part_path="$final_path.part"

echo "second text-anchor mirror curl queue started at $(date -Is)"
echo "model=$MODEL"
echo "anchor_label=$ANCHOR_LABEL"
echo "filename=$FILENAME"
echo "mirror_base=$MIRROR_BASE"
echo "url=$url"
echo "snapshot_dir=$snapshot_dir"
echo "final_path=$final_path"
echo "part_path=$part_path"
echo "stage33_run_dir=$STAGE33_RUN_DIR"
echo "curl_retry=$CURL_RETRY curl_retry_delay=$CURL_RETRY_DELAY max_download_attempts=$MAX_DOWNLOAD_ATTEMPTS resume_sleep_seconds=$RESUME_SLEEP_SECONDS"

headers="$(curl -sSIL --connect-timeout 30 --max-time 120 "$url")"
printf "%s\n" "$headers" > "$RUN_DIR/head_headers.txt"
expected_bytes="$(printf "%s\n" "$headers" | awk 'tolower($1)=="content-length:" {v=$2} END {gsub("\r","",v); print v}')"
if ! [[ "$expected_bytes" =~ ^[0-9]+$ ]]; then
  echo "could not determine expected content-length for $url" >&2
  exit 2
fi
echo "expected_bytes=$expected_bytes"

if [ -f "$final_path" ]; then
  final_bytes="$(stat -c%s "$final_path")"
  echo "existing final_bytes=$final_bytes"
  if [ "$final_bytes" -eq "$expected_bytes" ]; then
    echo "final shard already complete; skipping download"
  else
    echo "existing final shard has wrong size; moving to .part"
    mv "$final_path" "$part_path"
  fi
fi

if [ ! -f "$final_path" ]; then
  if [ ! -f "$part_path" ]; then
    incomplete="$(find "$cache_dir/blobs" -maxdepth 1 -type f -name '*.incomplete' -size +100M | sort | tail -n 1 || true)"
    if [ -n "$incomplete" ]; then
      echo "seeding part file from existing incomplete blob: $incomplete"
      cp "$incomplete" "$part_path"
    fi
  fi

  attempt=1
  stagnant_attempts=0
  while true; do
    actual_bytes="$(stat -c%s "$part_path" 2>/dev/null || echo 0)"
    echo "download_attempt=$attempt actual_bytes=$actual_bytes expected_bytes=$expected_bytes at $(date -Is)"
    if [ "$actual_bytes" -eq "$expected_bytes" ]; then
      break
    fi
    if [ "$actual_bytes" -gt "$expected_bytes" ]; then
      bad_path="$part_path.oversized.$(date +%Y%m%d_%H%M%S)"
      echo "part file is larger than expected; moving to $bad_path" >&2
      mv "$part_path" "$bad_path"
      actual_bytes=0
    fi

    set +e
    curl -L --fail \
      --retry "$CURL_RETRY" \
      --retry-delay "$CURL_RETRY_DELAY" \
      --retry-all-errors \
      --retry-connrefused \
      --connect-timeout 30 \
      --speed-time 300 \
      --speed-limit 1024 \
      -C - \
      -o "$part_path" \
      "$url"
    curl_rc=$?
    set -e

    next_bytes="$(stat -c%s "$part_path" 2>/dev/null || echo 0)"
    echo "curl_rc=$curl_rc next_bytes=$next_bytes expected_bytes=$expected_bytes at $(date -Is)"
    if [ "$next_bytes" -eq "$expected_bytes" ]; then
      break
    fi
    if [ "$attempt" -ge "$MAX_DOWNLOAD_ATTEMPTS" ]; then
      echo "downloaded shard size mismatch after retries: expected=$expected_bytes actual=$next_bytes" >&2
      exit 2
    fi
    if [ "$next_bytes" -le "$actual_bytes" ]; then
      stagnant_attempts=$((stagnant_attempts + 1))
      echo "no byte progress on attempt $attempt; stagnant_attempts=$stagnant_attempts" >&2
    else
      stagnant_attempts=0
    fi
    sleep "$RESUME_SLEEP_SECONDS"
    attempt=$((attempt + 1))
  done

  actual_bytes="$(stat -c%s "$part_path")"
  echo "actual_bytes=$actual_bytes"
  mv "$part_path" "$final_path"
fi

find "$cache_dir/blobs" -maxdepth 1 -type f -name '*.incomplete' -delete

python scripts/build_second_text_anchor_preflight.py \
  --models "$MODEL" \
  --reference-model "Qwen/Qwen2.5-7B-Instruct" \
  --output-dir "$RUN_DIR/second_text_anchor_preflight"

python scripts/build_second_text_anchor_preflight.py

python - "$RUN_DIR/second_text_anchor_preflight/second_text_anchor_preflight_decision.json" <<'PY'
import json
import sys
from pathlib import Path

decision = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if decision.get("decision") != "second_text_anchor_preflight_ready":
    raise SystemExit(
        "second text anchor still not ready after mirror curl download: "
        + decision.get("decision", "missing_decision")
    )
PY

MODEL="$MODEL" \
ANCHOR_LABEL="$ANCHOR_LABEL" \
RUN_DIR="$STAGE33_RUN_DIR" \
ALLOW_MODEL_DOWNLOAD=0 \
PREFETCH_MODEL=0 \
bash scripts/queue_stage33_high_capacity_anchor.sh

echo "second text-anchor mirror curl + Stage-33 queue finished at $(date -Is)"
