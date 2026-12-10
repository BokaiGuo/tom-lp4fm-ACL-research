#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _csv_ints(value: str) -> list[int]:
    return [int(part) for part in _csv_values(value)]


def _safe_name(value: str) -> str:
    return (
        value.replace("-", "m")
        .replace("+", "p")
        .replace("/", "_")
        .replace(" ", "_")
    )


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _base_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/run_role_coded_probe.py",
        "--manifest",
        args.manifest,
        "--classification-train-jsonl",
        args.classification_train_jsonl,
        "--classification-test-jsonl",
        args.classification_test_jsonl,
        "--hard-application-jsonl",
        args.hard_application_jsonl,
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--seed",
        str(args.seed),
    ]
    if args.mock:
        cmd.extend(["--mock", "--mock-feature-dim", str(args.mock_feature_dim)])
    else:
        cmd.extend(
            [
                "--model",
                args.model,
                "--device",
                args.device,
                "--dtype",
                args.dtype,
                "--batch-size",
                str(args.batch_size),
            ]
        )
        if args.refresh_token_positions:
            cmd.append("--refresh-token-positions")
    for flag in (
        "max_train",
        "max_test",
        "max_hard",
        "max_train_per_label",
        "max_test_per_label",
        "max_hard_per_cell",
    ):
        value = getattr(args, flag)
        if value is not None:
            cmd.extend([f"--{flag.replace('_', '-')}", str(value)])
    return cmd


def _read_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run role-coded probes across a layer/readout site grid."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--classification-train-jsonl", required=True)
    parser.add_argument("--classification-test-jsonl", required=True)
    parser.add_argument("--hard-application-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mock-feature-dim", type=int, default=64)
    parser.add_argument("--layers", default="-1,-4,-8")
    parser.add_argument(
        "--readout-keys",
        default=(
            "final_token,description_last,initial_belief_binding,"
            "move_reality_binding,query_binding"
        ),
    )
    parser.add_argument("--refresh-token-positions", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--max-hard", type=int, default=None)
    parser.add_argument("--max-train-per-label", type=int, default=None)
    parser.add_argument("--max-test-per-label", type=int, default=None)
    parser.add_argument("--max-hard-per-cell", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.mock and not args.model:
        raise SystemExit("--model is required unless --mock is set.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = _base_command(args)
    rows: list[dict[str, Any]] = []
    for layer in _csv_ints(args.layers):
        for readout_key in _csv_values(args.readout_keys):
            cell_dir = output_dir / f"layer_{_safe_name(str(layer))}__{_safe_name(readout_key)}"
            cmd = [
                *base_cmd,
                "--layer",
                str(layer),
                "--readout-key",
                readout_key,
                "--output-dir",
                str(cell_dir),
            ]
            result = subprocess.run(
                cmd,
                cwd=Path(__file__).resolve().parents[1],
                text=True,
                capture_output=True,
                check=False,
            )
            (cell_dir / "stdout.log").write_text(result.stdout, encoding="utf-8")
            (cell_dir / "stderr.log").write_text(result.stderr, encoding="utf-8")
            row: dict[str, Any] = {
                "layer": layer,
                "readout_key": readout_key,
                "output_dir": str(cell_dir),
                "returncode": result.returncode,
            }
            metrics_path = cell_dir / "probe_metrics.json"
            if result.returncode == 0 and metrics_path.exists():
                metrics = _read_metrics(metrics_path)
                row.update(
                    {
                        "mode": metrics["mode"],
                        "model": metrics["model"],
                        "n_train": metrics["n_train"],
                        "n_test": metrics["n_test"],
                        "n_hard": metrics["n_hard"],
                        "probe_train_accuracy": metrics["probe"]["train_accuracy"],
                        "probe_test_accuracy": metrics["probe"]["test_accuracy"],
                        "shuffled_train_accuracy": metrics["shuffled_label_control"][
                            "train_accuracy"
                        ],
                        "shuffled_test_accuracy": metrics["shuffled_label_control"][
                            "test_accuracy"
                        ],
                        "test_accuracy_minus_shuffled": metrics[
                            "test_accuracy_minus_shuffled"
                        ],
                    }
                )
            else:
                row["error_tail"] = result.stderr[-1000:]
                if not args.continue_on_error:
                    rows.append(row)
                    _write_csv(output_dir / "probe_grid_summary.csv", rows)
                    raise SystemExit(result.returncode or 1)
            rows.append(row)
    summary_path = output_dir / "probe_grid_summary.csv"
    _write_csv(summary_path, rows)
    report = [
        "# Probe Site Grid Report",
        "",
        f"- Summary CSV: `{summary_path}`",
        f"- Layers: `{args.layers}`",
        f"- Readout keys: `{args.readout_keys}`",
        f"- Mock: `{bool(args.mock)}`",
        "",
        "## Claim Boundary",
        "",
        (
            "This grid is probe evidence only. Treat final-token readouts as "
            "late answer/output-state diagnostics; story/query readouts are the "
            "only candidates for local belief-binding claims, and still require "
            "intervention evidence."
        ),
        "",
    ]
    (output_dir / "probe_site_grid_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print(f"wrote probe grid summary to {summary_path}")


if __name__ == "__main__":
    main()
