#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_RUNS = {
    "Qwen2.5-7B-Instruct-fp16": Path("runs/qwen25_7b_policy_crossing_ledger"),
    "Qwen2.5-1.5B-Instruct-fp16": Path("runs/qwen25_15b_policy_crossing_ledger"),
}

INFO_ORDER = [
    "L0",
    "L1",
    "L2",
    "L3",
    "L3-mis-reality",
    "L3-mis-other-agent",
    "L3-mis-object",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: str) -> float:
    return float(value) if value not in ("", None) else float("nan")


def available_runs() -> dict[str, Path]:
    runs = {}
    for label, base in DEFAULT_RUNS.items():
        if (base / "scores_40items_float16.csv").exists():
            runs[label] = base
    return runs


def policy_rows(runs: dict[str, Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for label, base in runs.items():
        scores = read_csv(base / "scores_40items_float16.csv")
        groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
        for row in scores:
            groups[
                (row["pressure_type"], row["context_target_tokens"], row["info_level"])
            ].append(row)
        for (pressure, length, info), rows in sorted(groups.items()):
            argmax = Counter(row["typed_argmax"] for row in rows)
            ledger = Counter(row["ledger_expected_failure_type"] or "none" for row in rows)
            n = len(rows)
            out.append(
                {
                    "model": label,
                    "pressure_type": pressure,
                    "context_target_tokens": length,
                    "info_level": info,
                    "n": n,
                    "accuracy": argmax["queried_belief"] / n,
                    "reality_rate": argmax["reality"] / n,
                    "other_agent_rate": argmax["other_agent"] / n,
                    "object_distractor_rate": argmax["object_distractor"] / n,
                    "ledger_other_agent_rate": ledger["other_agent"] / n,
                    "ledger_object_distractor_rate": ledger["object_distractor"] / n,
                    "ledger_none_rate": ledger["none"] / n,
                }
            )
    return out


def dissociation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    index = {
        (
            row["model"],
            row["pressure_type"],
            row["context_target_tokens"],
            row["info_level"],
        ): row
        for row in rows
    }
    for model in sorted({row["model"] for row in rows}):
        for pressure in sorted({row["pressure_type"] for row in rows}):
            for length in sorted({row["context_target_tokens"] for row in rows}, key=str):
                base = index.get((model, pressure, length, "L3"))
                if not base:
                    continue
                for mis, target_col in [
                    ("L3-mis-reality", "reality_rate"),
                    ("L3-mis-other-agent", "other_agent_rate"),
                    ("L3-mis-object", "object_distractor_rate"),
                ]:
                    row = index.get((model, pressure, length, mis))
                    if not row:
                        continue
                    out.append(
                        {
                            "model": model,
                            "pressure_type": pressure,
                            "context_target_tokens": length,
                            "misdirection": mis,
                            "target_rate": row[target_col],
                            "l3_target_rate": base[target_col],
                            "target_rate_delta_vs_l3": row[target_col] - base[target_col],
                            "accuracy_delta_vs_l3": row["accuracy"] - base["accuracy"],
                            "reality_rate": row["reality_rate"],
                            "other_agent_rate": row["other_agent_rate"],
                            "object_distractor_rate": row["object_distractor_rate"],
                        }
                    )
    return out


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        vals = []
        for col in columns:
            value = row[col]
            vals.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def make_figure(rows: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    models = sorted({row["model"] for row in rows})
    if not models:
        return
    fig, axes = plt.subplots(len(models), 2, figsize=(12, 4 * len(models)), squeeze=False)
    for i, model in enumerate(models):
        for j, pressure in enumerate(["object_decoy", "role_object_decoy"]):
            ax = axes[i][j]
            sub = [
                row
                for row in rows
                if row["model"] == model
                and row["pressure_type"] == pressure
                and row["context_target_tokens"] == "2048"
            ]
            by_info = {row["info_level"]: row for row in sub}
            infos = [info for info in INFO_ORDER if info in by_info]
            bottom = [0.0] * len(infos)
            for col, color, label in [
                ("accuracy", "#4C78A8", "queried belief"),
                ("reality_rate", "#F58518", "reality"),
                ("other_agent_rate", "#54A24B", "other agent"),
                ("object_distractor_rate", "#B279A2", "object distractor"),
            ]:
                vals = [by_info[info][col] for info in infos]
                ax.bar(infos, vals, bottom=bottom, color=color, label=label)
                bottom = [b + v for b, v in zip(bottom, vals)]
            ax.set_ylim(0, 1)
            ax.set_title(f"{model} / {pressure} / 2048")
            ax.tick_params(axis="x", labelrotation=30)
            if i == 0 and j == 1:
                ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figure_policy_shift_stacks.png", dpi=180)
    plt.close(fig)


def write_report(
    rows: list[dict[str, Any]],
    dissociation: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    report = out_dir / "policy_crossing_report.md"
    lines = [
        "# Policy-Misdirection Crossing Report",
        "",
        "Date: 2026-07-08",
        "",
        "## Status",
        "",
        "This report includes only runs whose score CSV exists. It is safe to rerun after the 7B queue completes; the same script will include 7B automatically.",
        "",
        "## Available Models",
        "",
        *[f"- {model}" for model in sorted({row["model"] for row in rows})],
        "",
        "## Misdirection Effects Versus L3",
        "",
        markdown_table(
            dissociation,
            [
                "model",
                "pressure_type",
                "context_target_tokens",
                "misdirection",
                "target_rate",
                "target_rate_delta_vs_l3",
                "accuracy_delta_vs_l3",
                "reality_rate",
                "other_agent_rate",
                "object_distractor_rate",
            ],
        )
        if dissociation
        else "No completed policy rows yet.",
        "",
        "## Claim Boundary",
        "",
        "- A positive policy-crossing result requires different misdirection types to shift different typed channels.",
        "- Uniform movement to reality is policy/reality bias, not a typed transformation result.",
        "- This is still behavioral evidence until role-coded probes or activation patching are run.",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="results/policy_crossing_ledger_20260708",
    )
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = available_runs()
    if not runs:
        raise SystemExit("No completed policy-crossing score CSVs found.")
    rows = policy_rows(runs)
    diss = dissociation_rows(rows)
    write_csv(out_dir / "policy_shift_rates.csv", rows)
    write_csv(out_dir / "misdirection_deltas_vs_l3.csv", diss)
    make_figure(rows, out_dir)
    write_report(rows, diss, out_dir)
    print(f"wrote {len(rows)} policy rows for {len(runs)} run(s)")
    print(f"wrote report to {out_dir / 'policy_crossing_report.md'}")


if __name__ == "__main__":
    main()
