#!/usr/bin/env python3
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


STAMP = "20260718"
ROOT_DIR = Path(f"runs/all_model_all_experiments_{STAMP}")
STATUS_DIR = Path(f"results/oral_readiness_pack_20260707/all_model_all_experiments_{STAMP}")
MANIFEST = STATUS_DIR / "all_model_all_experiments_manifest.csv"
STATUS_CSV = STATUS_DIR / "all_model_all_experiments_status.csv"
STATUS_MD = STATUS_DIR / "all_model_all_experiments_status.md"

MODELS = [
    ("qwen3_06b", "Qwen/Qwen3-0.6B", "small_text"),
    ("qwen25_15b_instruct", "Qwen/Qwen2.5-1.5B-Instruct", "small_text"),
    ("qwen25_7b_instruct", "Qwen/Qwen2.5-7B-Instruct", "reference_text"),
    ("qwen25_7b_base", "Qwen/Qwen2.5-7B", "high_capacity_text"),
    ("qwen3_8b", "Qwen/Qwen3-8B", "high_capacity_text"),
    ("deepseek_r1_distill_qwen_7b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "high_capacity_text"),
]

EXPERIMENTS = [
    "stage14_policy_channel",
    "stage16_readout_shortcut",
    "stage17_component_writer",
    "stage18_distributed_writer",
    "stage19_readout_layer_sweep",
    "stage20_readout_subspace",
    "stage23_heldout_items",
    "stage24_answer_simplex",
    "stage25_functional_answer_simplex",
    "stage32_shared_basis",
    "stage33_anchor",
]


def expected_file(model_label: str, experiment: str) -> Path:
    run_dir = ROOT_DIR / model_label / experiment
    audit_dir = STATUS_DIR / model_label / experiment
    names = {
        "stage14_policy_channel": run_dir / "stage14_intervention_decision.json",
        "stage16_readout_shortcut": audit_dir / "stage16_readout_shortcut_decision.json",
        "stage17_component_writer": audit_dir / "stage17_component_writer_decision.json",
        "stage18_distributed_writer": audit_dir / "stage18_distributed_writer_decision.json",
        "stage19_readout_layer_sweep": audit_dir / "stage19_readout_layer_sweep_decision.json",
        "stage20_readout_subspace": audit_dir / "stage20_readout_subspace_decision.json",
        "stage23_heldout_items": audit_dir / "stage23_heldout_item_replication_decision.json",
        "stage24_answer_simplex": audit_dir / "stage24_answer_simplex_subspace_decision.json",
        "stage25_functional_answer_simplex": audit_dir / "stage25_functional_answer_simplex_model_family_decision.json",
        "stage32_shared_basis": audit_dir / "stage32_shared_answer_interface_basis_decision.json",
        "stage33_anchor": audit_dir / "stage33_high_capacity_anchor_decision.json",
    }
    return names[experiment]


def classify_row(expected: Path, log_file: Path) -> tuple[str, str]:
    if expected.exists() and expected.stat().st_size > 0:
        return "complete", "0"
    text = ""
    if log_file.exists():
        text = log_file.read_text(encoding="utf-8", errors="replace")[-12000:]
    if "CUDA out of memory" in text or "OutOfMemoryError" in text:
        return "environment_blocked:cuda_oom", "1"
    if "No space left on device" in text:
        return "environment_blocked:no_space", "1"
    if "KeyboardInterrupt" in text or "Terminated" in text:
        return "stopped_or_interrupted", "143"
    if text and "row started" in text and "row finished" not in text:
        return "stopped_or_interrupted", "143"
    return "queued_pending", ""


def main() -> None:
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    status_rows = []
    for model_label, model, model_class in MODELS:
        for experiment in EXPERIMENTS:
            run_dir = ROOT_DIR / model_label / experiment
            audit_dir = STATUS_DIR / model_label / experiment
            expected = expected_file(model_label, experiment)
            log_file = ROOT_DIR / "logs" / f"{model_label}__{experiment}.log"
            status, exit_code = classify_row(expected, log_file)
            manifest_rows.append(
                {
                    "model_label": model_label,
                    "model": model,
                    "model_class": model_class,
                    "experiment": experiment,
                    "run_dir": str(run_dir),
                    "audit_dir": str(audit_dir),
                    "expected_file": str(expected),
                }
            )
            status_rows.append(
                {
                    "timestamp": "2026-07-23T14:25:00+08:00",
                    "model_label": model_label,
                    "model": model,
                    "experiment": experiment,
                    "status": status,
                    "exit_code": exit_code,
                    "run_dir": str(run_dir),
                    "audit_dir": str(audit_dir),
                    "expected_file": str(expected),
                    "log_file": str(log_file),
                }
            )

    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    with STATUS_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(status_rows[0]))
        writer.writeheader()
        writer.writerows(status_rows)

    counts = Counter(row["status"] for row in status_rows)
    lines = [
        "# All-Model All-Experiment Queue Status",
        "",
        "Recovered from existing decision JSONs and logs after a low-disk failed queue restart.",
        "Queue state is not scientific evidence until each row has a completed audit artifact.",
        "",
        "## Summary",
        "",
    ]
    for key in sorted(counts):
        lines.append(f"- `{key}`: `{counts[key]}`")
    lines.extend(
        [
            "",
            "## Rows",
            "",
            "| model | experiment | status | exit | expected | log |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for row in sorted(status_rows, key=lambda r: (r["model_label"], r["experiment"])):
        lines.append(
            f"| `{row['model_label']}` | `{row['experiment']}` | `{row['status']}` | "
            f"{row['exit_code']} | `{row['expected_file']}` | `{row['log_file']}` |"
        )
    lines.append("")
    STATUS_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"rebuilt {MANIFEST}, {STATUS_CSV}, and {STATUS_MD}")


if __name__ == "__main__":
    main()
