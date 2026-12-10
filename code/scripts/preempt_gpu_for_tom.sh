#!/usr/bin/env bash
set -euo pipefail

MIN_FREE_MB="${MIN_FREE_MB:-13000}"

free_mb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1
}

current="$(free_mb || true)"
if [[ "$current" =~ ^[0-9]+$ ]] && (( current >= MIN_FREE_MB )); then
  exit 0
fi

if command -v ollama >/dev/null 2>&1; then
  while read -r model; do
    [[ -n "$model" ]] && ollama stop "$model" || true
  done < <(ollama ps 2>/dev/null | awk 'NR>1 {print $1}')
fi

while IFS=, read -r pid process_name _used_memory; do
  pid="${pid// /}"
  process_name="${process_name# }"
  [[ "$pid" =~ ^[0-9]+$ ]] || continue
  owner="$(ps -o user= -p "$pid" 2>/dev/null | xargs || true)"
  command_line="$(ps -o args= -p "$pid" 2>/dev/null || true)"
  if [[ "$owner" == "$USER" ]] \
      && [[ "$process_name" != *Xorg* ]] \
      && [[ "$process_name" != *gnome* ]] \
      && [[ "$command_line" != *preempt_gpu_for_tom* ]]; then
    kill -TERM "$pid" 2>/dev/null || true
  fi
done < <(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)

sleep 5
current="$(free_mb || true)"
if ! [[ "$current" =~ ^[0-9]+$ ]] || (( current < MIN_FREE_MB )); then
  printf 'GPU preemption incomplete: free_mb=%s required=%s\n' "${current:-unknown}" "$MIN_FREE_MB" >&2
  exit 2
fi
printf 'GPU preemption complete: free_mb=%s required=%s\n' "$current" "$MIN_FREE_MB"
