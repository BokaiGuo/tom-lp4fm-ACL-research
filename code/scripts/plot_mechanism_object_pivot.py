#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _plot(rows: list[dict[str, str]], output: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = sorted(
        rows,
        key=lambda row: (
            row["pressure_type"],
            int(row["context_target_tokens"]),
            row["counterfactual_world"],
        ),
    )
    labels = [
        f"{row['pressure_type'].replace('_decoy', '')}\n{row['context_target_tokens']}\n{row['counterfactual_world'].replace('L3-mis-', '')}"
        for row in rows
    ]
    budget_drop = [_float(row, "mean_policy_budget_drop") for row in rows]
    semantic_budget = [_float(row, "mean_world_semantic_recovery_budget") for row in rows]
    capture = [_float(row, "policy_capture_rate") for row in rows]
    retention = [_float(row, "semantic_retention_rate") for row in rows]
    off_policy = [_float(row, "off_policy_leak_rate") for row in rows]
    gate = [int(float(row["flip_budget_gate_passed"])) for row in rows]

    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), constrained_layout=True)

    ax = axes[0]
    colors = ["#2166ac" if value >= 0 else "#b2182b" for value in budget_drop]
    ax.bar(x, budget_drop, color=colors, alpha=0.88, label="policy budget drop")
    ax.scatter(
        x,
        semantic_budget,
        marker="D",
        color="#4d4d4d",
        s=34,
        label="semantic recovery budget",
        zorder=3,
    )
    for idx, passed in enumerate(gate):
        if passed:
            ax.text(idx, budget_drop[idx] + 0.18, "gate", ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color="0.25", linewidth=0.8)
    ax.set_ylabel("logit budget")
    ax.set_title("Typed Controller Flip-Budget Surface")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(frameon=False, ncols=2, loc="upper left")

    ax = axes[1]
    width = 0.24
    ax.bar(x - width, capture, width, color="#1b9e77", label="policy capture")
    ax.bar(x, retention, width, color="#7570b3", label="semantic retention")
    ax.bar(x + width, off_policy, width, color="#d95f02", label="off-policy leak")
    ax.axhline(0.2, color="0.4", linestyle="--", linewidth=0.8)
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Controller Outcomes Under Counterfactual Policy Pressure")
    ax.legend(frameon=False, ncols=3, loc="upper left")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="0.9", linewidth=0.8)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot typed controller flip-budget surface.")
    parser.add_argument(
        "--summary",
        default=(
            "results/oral_readiness_pack_20260707/"
            "mechanism_object_pivot/typed_controller_flip_budget_summary.csv"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "results/oral_readiness_pack_20260707/"
            "mechanism_object_pivot/figure_typed_controller_flip_budget.png"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _plot(_read_csv(args.summary), Path(args.output))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
