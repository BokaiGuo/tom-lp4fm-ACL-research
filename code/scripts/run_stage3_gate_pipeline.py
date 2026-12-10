#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _run(cmd: list[str], dry_run: bool) -> dict[str, Any]:
    printable = " ".join(cmd)
    print(f"+ {printable}")
    if dry_run:
        return {"cmd": printable, "returncode": 0, "stdout": "", "stderr": ""}
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    result.check_returncode()
    return {
        "cmd": printable,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def _write_report(
    path: Path,
    args: argparse.Namespace,
    commands: list[dict[str, Any]],
) -> None:
    promotion_rows = (
        _read_csv(Path(args.promotion_output))
        if Path(args.promotion_output).exists()
        else []
    )
    model_rows = [
        row for row in promotion_rows if row.get("model") == args.model_label
    ]
    candidate_rows = [
        row for row in model_rows if row.get("promotion_decision") == "mechanism_candidate"
    ]
    promoted_hard = _line_count(Path(args.output_dir) / "promoted_hard_application_stimuli.jsonl")
    promoted_patch = _line_count(Path(args.output_dir) / "promoted_patching_stimuli.jsonl")
    patch_pairs = max(
        0,
        _line_count(Path(args.output_dir) / "promoted_patching_pairs.csv") - 1,
    )
    manifest_rows = max(
        0,
        _line_count(Path(args.output_dir) / "promoted_probe_manifest.csv") - 1,
    )
    lines = [
        "# Stage-3 Gate Pipeline Report",
        "",
        "This report records an orchestration run. It does not contain mechanism evidence.",
        "",
        f"- Model label: `{args.model_label}`",
        f"- Model path: `{args.model}`",
        f"- Score CSV: `{args.score_csv}`",
        f"- Promotion rows for model: `{len(model_rows)}`",
        f"- Mechanism-candidate rows for model: `{len(candidate_rows)}`",
        f"- Promoted hard rows: `{promoted_hard}`",
        f"- Promoted patching rows: `{promoted_patch}`",
        f"- Promoted patching pairs: `{patch_pairs}`",
        f"- Promoted probe manifest rows: `{manifest_rows}`",
        "",
        "## Commands",
        "",
    ]
    for command in commands:
        lines.extend(["```bash", command["cmd"], "```", ""])
    lines.extend(
        [
            "## Claim Boundary",
            "",
            "Allowed now: Stage-3 policy rows were analyzed, promoted, and converted into execution inputs.",
            "",
            "Forbidden now: treating promotion, prepared inputs, or queued commands as hidden-state probe or patching evidence.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the no-GPU Stage-3 gate pipeline after a policy-crossing score "
            "CSV exists: analyze policy shifts, promote cells, and prepare "
            "model-filtered probe/patching inputs."
        )
    )
    parser.add_argument(
        "--model-label",
        default="Qwen2.5-7B-Instruct-fp16",
        help="Exact model label used in policy-crossing CSV outputs.",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--stimuli-jsonl",
        default="runs/qwen25_7b_policy_crossing_ledger/stimuli_40items.jsonl",
    )
    parser.add_argument(
        "--score-csv",
        default="runs/qwen25_7b_policy_crossing_ledger/scores_40items_float16.csv",
    )
    parser.add_argument(
        "--analysis-output-dir",
        default="results/policy_crossing_ledger_20260708",
    )
    parser.add_argument(
        "--promotion-output",
        default="results/policy_crossing_ledger_20260708/policy_cell_promotion.csv",
    )
    parser.add_argument(
        "--promotion-report",
        default="results/policy_crossing_ledger_20260708/policy_cell_promotion_report.md",
    )
    parser.add_argument(
        "--probe-manifest",
        default="runs/probes/role_coded_probe_manifest_smoke_20260708/probe_manifest.csv",
    )
    parser.add_argument(
        "--classification-train-jsonl",
        default="runs/probes/role_coded_probe_manifest_smoke_20260708/classification_train_stimuli.jsonl",
    )
    parser.add_argument(
        "--classification-test-jsonl",
        default="runs/probes/role_coded_probe_manifest_smoke_20260708/classification_test_stimuli.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/stage3_promoted/qwen25_7b_policy_promoted",
    )
    parser.add_argument("--min-delta", type=float, default=0.20)
    parser.add_argument("--min-target-rate", type=float, default=0.30)
    parser.add_argument("--max-offtarget-rate", type=float, default=0.25)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--min-free-mib", type=int, default=14500)
    parser.add_argument("--probe-layer", type=int, default=-1)
    parser.add_argument("--probe-readout-key", default="final_token")
    parser.add_argument("--patch-layers", default="-2,-4,-8")
    parser.add_argument(
        "--patch-surfaces",
        default="description_last,queried_agent,object_name,source,target,random_token,all_binding_markers",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    score_csv = Path(args.score_csv)
    if not score_csv.exists() and not args.dry_run:
        raise SystemExit(
            f"Required policy score CSV is missing: {score_csv}. "
            "Keep the scoring job queued; rerun this pipeline after it completes."
        )

    analysis_dir = Path(args.analysis_output_dir)
    promotion_output = Path(args.promotion_output)
    promotion_report = Path(args.promotion_report)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    commands = [
        [
            sys.executable,
            "scripts/analyze_policy_crossing.py",
            "--output-dir",
            str(analysis_dir),
        ],
        [
            sys.executable,
            "scripts/promote_policy_cells.py",
            "--deltas",
            str(analysis_dir / "misdirection_deltas_vs_l3.csv"),
            "--output",
            str(promotion_output),
            "--report",
            str(promotion_report),
            "--min-delta",
            str(args.min_delta),
            "--min-target-rate",
            str(args.min_target_rate),
            "--max-offtarget-rate",
            str(args.max_offtarget_rate),
        ],
        [
            sys.executable,
            "scripts/prepare_stage3_promoted_inputs.py",
            "--stimuli-jsonl",
            args.stimuli_jsonl,
            "--score-csv",
            args.score_csv,
            "--promotion-csv",
            str(promotion_output),
            "--probe-manifest",
            args.probe_manifest,
            "--classification-train-jsonl",
            args.classification_train_jsonl,
            "--classification-test-jsonl",
            args.classification_test_jsonl,
            "--output-dir",
            str(output_dir),
            "--model",
            args.model,
            "--model-label-filter",
            args.model_label,
            "--dtype",
            args.dtype,
            "--batch-size",
            str(args.batch_size),
            "--min-free-mib",
            str(args.min_free_mib),
            "--probe-layer",
            str(args.probe_layer),
            "--probe-readout-key",
            args.probe_readout_key,
            f"--patch-layers={args.patch_layers}",
            f"--patch-surfaces={args.patch_surfaces}",
        ],
    ]

    results = [_run(command, dry_run=args.dry_run) for command in commands]
    _write_report(output_dir / "stage3_gate_pipeline_report.md", args, results)
    print(f"wrote report to {output_dir / 'stage3_gate_pipeline_report.md'}")


if __name__ == "__main__":
    main()
