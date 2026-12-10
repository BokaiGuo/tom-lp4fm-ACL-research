#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="${STAMP:-20260718}"
ROOT_DIR="${ROOT_DIR:-runs/all_model_all_experiments_${STAMP}}"
STATUS_DIR="${STATUS_DIR:-results/oral_readiness_pack_20260707/all_model_all_experiments_${STAMP}}"
MANIFEST="$STATUS_DIR/all_model_all_experiments_manifest.csv"
STATUS_CSV="$STATUS_DIR/all_model_all_experiments_status.csv"
STATUS_MD="$STATUS_DIR/all_model_all_experiments_status.md"
PID_FILE="${PID_FILE:-runs/all_model_all_experiments_${STAMP}.pid}"

BASE_STIMULI_JSONL="${BASE_STIMULI_JSONL:-runs/qwen25_7b_policy_crossing_ledger/stimuli_40items.jsonl}"
HELDOUT_STIMULI_JSONL="${HELDOUT_STIMULI_JSONL:-runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl}"
MAX_USED_MIB="${MAX_USED_MIB:-3500}"
POLL_SECONDS="${POLL_SECONDS:-120}"
PROGRESS_EVERY="${PROGRESS_EVERY:-40}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-40}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DTYPE="${DTYPE:-float16}"
MAX_MEMORY="${MAX_MEMORY:-0=14GiB,cpu=48GiB}"
LOAD_IN_8BIT="${LOAD_IN_8BIT:-1}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
FORCE_RERUN="${FORCE_RERUN:-0}"

mkdir -p "$ROOT_DIR/logs" "$STATUS_DIR" "$(dirname "$PID_FILE")"
echo "$$" > "$PID_FILE"

timestamp() {
  date -Is
}

csv_escape() {
  local value="${1:-}"
  value="${value//\"/\"\"}"
  printf '"%s"' "$value"
}

write_status_header() {
  {
    echo "timestamp,model_label,model,experiment,status,exit_code,run_dir,audit_dir,expected_file,log_file"
  } > "$STATUS_CSV"
}

append_status() {
  local model_label="$1"
  local model="$2"
  local experiment="$3"
  local status="$4"
  local exit_code="$5"
  local run_dir="$6"
  local audit_dir="$7"
  local expected_file="$8"
  local log_file="$9"
  {
    csv_escape "$(timestamp)"; printf ','
    csv_escape "$model_label"; printf ','
    csv_escape "$model"; printf ','
    csv_escape "$experiment"; printf ','
    csv_escape "$status"; printf ','
    csv_escape "$exit_code"; printf ','
    csv_escape "$run_dir"; printf ','
    csv_escape "$audit_dir"; printf ','
    csv_escape "$expected_file"; printf ','
    csv_escape "$log_file"; printf '\n'
  } >> "$STATUS_CSV"
}

write_markdown_status() {
  python - "$STATUS_CSV" "$STATUS_MD" <<'PY'
import csv
import sys
from collections import Counter
from pathlib import Path

csv_path = Path(sys.argv[1])
md_path = Path(sys.argv[2])
rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8"))) if csv_path.exists() else []
latest = {}
for row in rows:
    latest[(row["model_label"], row["experiment"])] = row
counts = Counter(row["status"] for row in latest.values())
lines = [
    "# All-Model All-Experiment Queue Status",
    "",
    "This is a background execution matrix. Queue state is not scientific evidence until each row has a completed audit artifact.",
    "",
    "## Summary",
    "",
]
for key in sorted(counts):
    lines.append(f"- `{key}`: `{counts[key]}`")
lines.extend([
    "",
    "## Rows",
    "",
    "| model | experiment | status | exit | expected | log |",
    "| --- | --- | --- | ---: | --- | --- |",
])
for row in sorted(latest.values(), key=lambda r: (r["model_label"], r["experiment"])):
    lines.append(
        f"| `{row['model_label']}` | `{row['experiment']}` | `{row['status']}` | "
        f"{row['exit_code']} | `{row['expected_file']}` | `{row['log_file']}` |"
    )
lines.append("")
md_path.write_text("\n".join(lines), encoding="utf-8")
PY
}

write_manifest() {
  {
    echo "model_label,model,model_class,experiment,run_dir,audit_dir,expected_file"
    for spec in \
      "qwen3_06b|Qwen/Qwen3-0.6B|small_text" \
      "qwen25_15b_instruct|Qwen/Qwen2.5-1.5B-Instruct|small_text" \
      "qwen25_7b_instruct|Qwen/Qwen2.5-7B-Instruct|reference_text" \
      "qwen25_7b_base|Qwen/Qwen2.5-7B|high_capacity_text" \
      "qwen3_8b|Qwen/Qwen3-8B|high_capacity_text" \
      "deepseek_r1_distill_qwen_7b|deepseek-ai/DeepSeek-R1-Distill-Qwen-7B|high_capacity_text"
    do
      IFS='|' read -r model_label model model_class <<< "$spec"
      for experiment in \
        stage14_policy_channel \
        stage16_readout_shortcut \
        stage17_component_writer \
        stage18_distributed_writer \
        stage19_readout_layer_sweep \
        stage20_readout_subspace \
        stage23_heldout_items \
        stage24_answer_simplex \
        stage25_functional_answer_simplex \
        stage32_shared_basis \
        stage33_anchor
      do
        run_dir="$ROOT_DIR/$model_label/$experiment"
        audit_dir="$STATUS_DIR/$model_label/$experiment"
        case "$experiment" in
          stage14_policy_channel) expected="$run_dir/stage14_intervention_decision.json" ;;
          stage16_readout_shortcut) expected="$audit_dir/stage16_readout_shortcut_decision.json" ;;
          stage17_component_writer) expected="$audit_dir/stage17_component_writer_decision.json" ;;
          stage18_distributed_writer) expected="$audit_dir/stage18_distributed_writer_decision.json" ;;
          stage19_readout_layer_sweep) expected="$audit_dir/stage19_readout_layer_sweep_decision.json" ;;
          stage20_readout_subspace) expected="$audit_dir/stage20_readout_subspace_decision.json" ;;
          stage23_heldout_items) expected="$audit_dir/stage23_heldout_item_replication_decision.json" ;;
          stage24_answer_simplex) expected="$audit_dir/stage24_answer_simplex_subspace_decision.json" ;;
          stage25_functional_answer_simplex) expected="$audit_dir/stage25_functional_answer_simplex_model_family_decision.json" ;;
          stage32_shared_basis) expected="$audit_dir/stage32_shared_answer_interface_basis_decision.json" ;;
          stage33_anchor) expected="$audit_dir/stage33_high_capacity_anchor_decision.json" ;;
        esac
        echo "$model_label,$model,$model_class,$experiment,$run_dir,$audit_dir,$expected"
      done
    done
  } > "$MANIFEST"
}

wait_for_gpu() {
  while true; do
    if ! command -v nvidia-smi >/dev/null 2>&1; then
      echo "nvidia-smi is not available; cannot run real local experiment" >&2
      return 1
    fi
    local used_mib total_mib
    used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    echo "gpu memory used=${used_mib}MiB total=${total_mib}MiB at $(timestamp)"
    if [[ "$used_mib" =~ ^[0-9]+$ ]] && [ "$used_mib" -le "$MAX_USED_MIB" ]; then
      return 0
    fi
    sleep "$POLL_SECONDS"
  done
}

dependency_block_reason() {
  local model_label="$1"
  local experiment="$2"
  local stage16_summary="$ROOT_DIR/$model_label/stage16_readout_shortcut/stage14_intervention_summary.csv"
  local stage17_summary="$ROOT_DIR/$model_label/stage17_component_writer/stage17_component_summary.csv"
  local stage19_matrix="$STATUS_DIR/$model_label/stage19_readout_layer_sweep/stage19_readout_layer_sweep_matrix.csv"

  case "$experiment" in
    stage17_component_writer)
      if [ ! -s "$stage16_summary" ]; then
        echo "missing_stage16_summary:$stage16_summary"
      fi
      ;;
    stage18_distributed_writer)
      if [ ! -s "$stage16_summary" ]; then
        echo "missing_stage16_summary:$stage16_summary"
      elif [ ! -s "$stage17_summary" ]; then
        echo "missing_stage17_summary:$stage17_summary"
      fi
      ;;
    stage19_readout_layer_sweep)
      if [ ! -s "$stage16_summary" ]; then
        echo "missing_stage16_summary:$stage16_summary"
      fi
      ;;
    stage20_readout_subspace)
      if [ ! -s "$stage19_matrix" ]; then
        echo "missing_stage19_matrix:$stage19_matrix"
      fi
      ;;
  esac
}

model_args() {
  local offload_folder="$1"
  MODEL_ARGS=(--device-map "$DEVICE_MAP" --dtype "$DTYPE")
  if [ -n "$MAX_MEMORY" ]; then
    MODEL_ARGS+=(--max-memory "$MAX_MEMORY")
  fi
  if [ -n "$offload_folder" ]; then
    mkdir -p "$offload_folder"
    MODEL_ARGS+=(--offload-folder "$offload_folder")
  fi
  if [ "$LOAD_IN_8BIT" = "1" ]; then
    MODEL_ARGS+=(--load-in-8bit)
  fi
  if [ "$LOAD_IN_4BIT" = "1" ]; then
    MODEL_ARGS+=(--load-in-4bit)
  fi
}

run_stage14_based() {
  local model="$1"
  local run_dir="$2"
  local plan="$3"
  local offload_folder="$4"
  local stimuli_jsonl="$5"
  model_args "$offload_folder"
  python scripts/run_stage14_flip_budget_interventions.py \
    --execution-plan "$plan" \
    --stimuli-jsonl "$stimuli_jsonl" \
    --model "$model" \
    --output-dir "$run_dir" \
    "${MODEL_ARGS[@]}" \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
}

run_stage20_based() {
  local model="$1"
  local run_dir="$2"
  local plan="$3"
  local offload_folder="$4"
  local stimuli_jsonl="$5"
  model_args "$offload_folder"
  python scripts/run_stage20_readout_subspace_interventions.py \
    --plan "$plan" \
    --stimuli-jsonl "$stimuli_jsonl" \
    --model "$model" \
    --output-dir "$run_dir" \
    "${MODEL_ARGS[@]}" \
    --refresh-token-positions \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
}

run_stage17() {
  local model="$1"
  local run_dir="$2"
  local offload_folder="$3"
  local stimuli_jsonl="$4"
  model_args "$offload_folder"
  python scripts/run_stage17_component_writer_interventions.py \
    --execution-plan results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage17_component_writer_plan.csv \
    --stimuli-jsonl "$stimuli_jsonl" \
    --model "$model" \
    --output-dir "$run_dir" \
    "${MODEL_ARGS[@]}" \
    --refresh-token-positions \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
}

run_stage18() {
  local model="$1"
  local run_dir="$2"
  local offload_folder="$3"
  local stimuli_jsonl="$4"
  model_args "$offload_folder"
  python scripts/run_stage18_distributed_writer_interventions.py \
    --execution-plan results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage18_distributed_writer_plan.csv \
    --stimuli-jsonl "$stimuli_jsonl" \
    --model "$model" \
    --output-dir "$run_dir" \
    "${MODEL_ARGS[@]}" \
    --refresh-token-positions \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
}

run_stage25() {
  local model="$1"
  local model_label="$2"
  local run_dir="$3"
  local audit_dir="$4"
  MODEL="$model" \
  REPLICATION_LABEL="${model_label}_all_model_functional_layer_sweep" \
  PLAN_DIR="$audit_dir" \
  RUN_DIR="$run_dir" \
  STIMULI_JSONL="$HELDOUT_STIMULI_JSONL" \
  MAX_USED_MIB="$MAX_USED_MIB" \
  POLL_SECONDS="$POLL_SECONDS" \
  PROGRESS_EVERY="$PROGRESS_EVERY" \
  CHECKPOINT_EVERY="$CHECKPOINT_EVERY" \
  DEVICE_MAP="$DEVICE_MAP" \
  DTYPE="$DTYPE" \
  MAX_MEMORY="$MAX_MEMORY" \
  OFFLOAD_FOLDER="$ROOT_DIR/offload/$model_label/stage25_functional_answer_simplex" \
  LOAD_IN_8BIT="$LOAD_IN_8BIT" \
  LOAD_IN_4BIT="$LOAD_IN_4BIT" \
  bash scripts/queue_stage25_high_capacity_functional_anchor.sh
}

run_stage32() {
  local model="$1"
  local model_label="$2"
  local run_dir="$3"
  local audit_dir="$4"
  local plan="$audit_dir/stage32_shared_answer_interface_basis_plan.csv"
  python scripts/build_stage32_shared_answer_interface_basis_plan.py \
    --reference-model "$model" \
    --replication-label "${model_label}_all_model_shared_basis" \
    --output-dir "$audit_dir"
  model_args "$ROOT_DIR/offload/$model_label/stage32_shared_basis"
  python scripts/run_stage32_shared_answer_interface_basis.py \
    --plan "$plan" \
    --stimuli-jsonl "$HELDOUT_STIMULI_JSONL" \
    --model "$model" \
    --output-dir "$run_dir" \
    "${MODEL_ARGS[@]}" \
    --basis-rank 3 \
    --refresh-token-positions \
    --progress-every "$PROGRESS_EVERY" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --resume-from-checkpoint
  python scripts/build_stage32_shared_answer_interface_basis_audit.py \
    --fit-csv "$run_dir/stage32_shared_basis_fit.csv" \
    --effects-csv "$run_dir/stage32_shared_answer_interface_effects.csv" \
    --basis-summary "$run_dir/stage32_shared_basis_summary.json" \
    --reference-model "$model" \
    --replication-label "${model_label}_all_model_shared_basis" \
    --output-dir "$audit_dir"
}

run_stage33() {
  local model="$1"
  local model_label="$2"
  local run_dir="$3"
  local audit_dir="$4"
  local plan="$audit_dir/stage33_high_capacity_anchor_plan.csv"
  python scripts/build_stage33_high_capacity_anchor_plan.py \
    --anchor-model "$model" \
    --anchor-label "${model_label}_all_model_anchor" \
    --anchor-role "all_model_answer_interface_anchor_or_scale_boundary" \
    --output-dir "$audit_dir"
  run_stage20_based "$model" "$run_dir" "$plan" "$ROOT_DIR/offload/$model_label/stage33_anchor" "$HELDOUT_STIMULI_JSONL"
  python scripts/build_stage33_high_capacity_anchor_audit.py \
    --run-dirs "$run_dir" \
    --anchor-model "$model" \
    --anchor-label "${model_label}_all_model_anchor" \
    --output-dir "$audit_dir"
}

run_one() {
  local model_label="$1"
  local model="$2"
  local experiment="$3"
  local run_dir="$4"
  local audit_dir="$5"
  mkdir -p "$run_dir" "$audit_dir"
  wait_for_gpu
  case "$experiment" in
    stage14_policy_channel)
      run_stage14_based "$model" "$run_dir" \
        results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage14_execution_plan.csv \
        "$ROOT_DIR/offload/$model_label/$experiment" \
        "$BASE_STIMULI_JSONL"
      ;;
    stage16_readout_shortcut)
      run_stage14_based "$model" "$run_dir" \
        results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage16_readout_shortcut_plan.csv \
        "$ROOT_DIR/offload/$model_label/$experiment" \
        "$BASE_STIMULI_JSONL"
      python scripts/build_stage16_readout_shortcut_audit.py --run-dirs "$run_dir" --output-dir "$audit_dir"
      ;;
    stage17_component_writer)
      run_stage17 "$model" "$run_dir" "$ROOT_DIR/offload/$model_label/$experiment" "$BASE_STIMULI_JSONL"
      python scripts/build_stage17_component_writer_audit.py \
        --component-run-dir "$run_dir" \
        --stage16-run-dir "$ROOT_DIR/$model_label/stage16_readout_shortcut" \
        --output-dir "$audit_dir"
      ;;
    stage18_distributed_writer)
      run_stage18 "$model" "$run_dir" "$ROOT_DIR/offload/$model_label/$experiment" "$BASE_STIMULI_JSONL"
      python scripts/build_stage18_distributed_writer_audit.py \
        --distributed-run-dir "$run_dir" \
        --stage16-run-dir "$ROOT_DIR/$model_label/stage16_readout_shortcut" \
        --stage17-run-dir "$ROOT_DIR/$model_label/stage17_component_writer" \
        --output-dir "$audit_dir"
      ;;
    stage19_readout_layer_sweep)
      run_stage14_based "$model" "$run_dir" \
        results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage19_readout_layer_sweep_plan.csv \
        "$ROOT_DIR/offload/$model_label/$experiment" \
        "$BASE_STIMULI_JSONL"
      python scripts/build_stage19_readout_layer_sweep_audit.py \
        --run-dirs "$run_dir" \
        --stage16-run-dir "$ROOT_DIR/$model_label/stage16_readout_shortcut" \
        --output-dir "$audit_dir"
      ;;
    stage20_readout_subspace)
      run_stage20_based "$model" "$run_dir" \
        results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage20_readout_subspace_plan.csv \
        "$ROOT_DIR/offload/$model_label/$experiment" \
        "$BASE_STIMULI_JSONL"
      python scripts/build_stage20_readout_subspace_audit.py \
        --run-dirs "$run_dir" \
        --stage19-matrix "$STATUS_DIR/$model_label/stage19_readout_layer_sweep/stage19_readout_layer_sweep_matrix.csv" \
        --output-dir "$audit_dir"
      ;;
    stage23_heldout_items)
      run_stage20_based "$model" "$run_dir" \
        results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage23_heldout_item_replication_plan.csv \
        "$ROOT_DIR/offload/$model_label/$experiment" \
        "$HELDOUT_STIMULI_JSONL"
      python scripts/build_stage23_heldout_item_replication_audit.py \
        --run-dirs "$run_dir" \
        --reference-model "$model" \
        --heldout-split "${model_label}_all_model" \
        --replication-label "${model_label}_all_model_heldout" \
        --output-dir "$audit_dir"
      ;;
    stage24_answer_simplex)
      run_stage20_based "$model" "$run_dir" \
        results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage24_answer_simplex_subspace_plan.csv \
        "$ROOT_DIR/offload/$model_label/$experiment" \
        "$HELDOUT_STIMULI_JSONL"
      python scripts/build_stage24_answer_simplex_subspace_audit.py \
        --run-dirs "$run_dir" \
        --reference-model "$model" \
        --replication-label "${model_label}_all_model_answer_simplex" \
        --output-dir "$audit_dir"
      ;;
    stage25_functional_answer_simplex)
      run_stage25 "$model" "$model_label" "$run_dir" "$audit_dir"
      ;;
    stage32_shared_basis)
      run_stage32 "$model" "$model_label" "$run_dir" "$audit_dir"
      ;;
    stage33_anchor)
      run_stage33 "$model" "$model_label" "$run_dir" "$audit_dir"
      ;;
    *)
      echo "unknown experiment: $experiment" >&2
      return 64
      ;;
  esac
}

write_manifest
write_status_header
write_markdown_status

echo "all-model all-experiment queue started at $(timestamp)"
echo "root_dir=$ROOT_DIR"
echo "status_dir=$STATUS_DIR"
echo "manifest=$MANIFEST"
echo "force_rerun=$FORCE_RERUN"

tail -n +2 "$MANIFEST" | while IFS=, read -r model_label model model_class experiment run_dir audit_dir expected_file
do
  log_file="$ROOT_DIR/logs/${model_label}__${experiment}.log"
  if [ "$FORCE_RERUN" != "1" ] && [ -s "$expected_file" ]; then
    append_status "$model_label" "$model" "$experiment" "skipped_existing_complete" "0" "$run_dir" "$audit_dir" "$expected_file" "$log_file"
    write_markdown_status
    continue
  fi
  dep_reason="$(dependency_block_reason "$model_label" "$experiment")"
  if [ -n "$dep_reason" ]; then
    append_status "$model_label" "$model" "$experiment" "dependency_blocked:$dep_reason" "65" "$run_dir" "$audit_dir" "$expected_file" "$log_file"
    write_markdown_status
    continue
  fi
  append_status "$model_label" "$model" "$experiment" "running" "" "$run_dir" "$audit_dir" "$expected_file" "$log_file"
  write_markdown_status
  (
    set -e
    echo "row started at $(timestamp)"
    echo "model_label=$model_label"
    echo "model=$model"
    echo "model_class=$model_class"
    echo "experiment=$experiment"
    echo "run_dir=$run_dir"
    echo "audit_dir=$audit_dir"
    run_one "$model_label" "$model" "$experiment" "$run_dir" "$audit_dir"
    echo "row finished at $(timestamp)"
  ) > "$log_file" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$expected_file" ]; then
    append_status "$model_label" "$model" "$experiment" "complete" "$rc" "$run_dir" "$audit_dir" "$expected_file" "$log_file"
  elif [ "$rc" -eq 0 ]; then
    append_status "$model_label" "$model" "$experiment" "missing_expected_after_success" "$rc" "$run_dir" "$audit_dir" "$expected_file" "$log_file"
  else
    append_status "$model_label" "$model" "$experiment" "failed" "$rc" "$run_dir" "$audit_dir" "$expected_file" "$log_file"
  fi
  write_markdown_status
done

python scripts/build_high_capacity_anchor_queue_status.py || true
python scripts/build_main_story_figure_pack.py || true
python scripts/build_oral_submission_gate.py || true

write_markdown_status
echo "all-model all-experiment queue finished at $(timestamp)"
