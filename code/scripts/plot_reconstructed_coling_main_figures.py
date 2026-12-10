#!/usr/bin/env python3
"""Generate the two decisive figures for the reconstructed COLING paper.

The script reads frozen analysis decisions rather than copying manuscript
numbers.  It writes vector paper assets, high-resolution previews, and a
machine-readable provenance record for numerical auditing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#202124"
GRID = "#D9D9D9"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig: plt.Figure, stem: Path) -> dict[str, str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "pdf": stem.with_suffix(".pdf"),
        "svg": stem.with_suffix(".svg"),
        "png": stem.with_suffix(".png"),
    }
    fig.savefig(
        outputs["pdf"],
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(
        outputs["svg"],
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"Date": None},
    )
    fig.savefig(
        outputs["png"],
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"Software": "ToM candidate-set audit"},
    )
    return {kind: sha256(path) for kind, path in outputs.items()}


def provenance_reversal(verdict: dict, stem: Path) -> tuple[list[dict], dict[str, str]]:
    labels = ["Qwen2.5-7B", "Llama-3.2-3B"]
    colors = [BLUE, ORANGE]
    markers = ["o", "s"]
    rows: list[dict] = []
    for label, color, marker, model in zip(
        labels, colors, markers, verdict["models"], strict=True
    ):
        metric = model["primary"]
        rows.append(
            {
                "checkpoint": label,
                "estimate": metric["estimate"],
                "ci_low": metric["ci_low"],
                "ci_high": metric["ci_high"],
                "n_worlds": metric["n_worlds"],
                "bootstrap_resamples": metric["n_bootstrap_valid"],
                "color": color,
                "marker": marker,
            }
        )

    fig, ax = plt.subplots(figsize=(3.45, 1.85), constrained_layout=True)
    y = np.arange(len(rows), dtype=float)
    for yi, row in zip(y, rows, strict=True):
        estimate = row["estimate"]
        ax.errorbar(
            estimate,
            yi,
            xerr=[[estimate - row["ci_low"]], [row["ci_high"] - estimate]],
            fmt=row["marker"],
            color=row["color"],
            markerfacecolor=row["color"],
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=6.2,
            capsize=2.5,
            linewidth=1.35,
            zorder=3,
        )
        ax.text(
            row["ci_high"] + 0.010,
            yi,
            f"{estimate * 100:+.2f} pp",
            ha="left",
            va="center",
            fontsize=7.2,
            color=INK,
        )

    ax.axvline(0, color="#777777", linewidth=0.9, linestyle="--", zorder=1)
    ax.set_xlim(-0.28, 0.125)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_yticks(y, [row["checkpoint"] for row in rows])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Other-agent minus generic focal capture", fontsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.tick_params(axis="x", labelsize=7.2)
    hashes = save(fig, stem)
    plt.close(fig)
    return rows, hashes


def metric_separation(decision: dict, stem: Path) -> tuple[list[dict], dict[str, str]]:
    metrics = decision["metrics"]
    conditions = ["Pairwise", "Full set"]
    x = np.arange(2, dtype=float)
    series = [
        (
            "Qwen2.5-7B",
            BLUE,
            "o",
            [metrics["qwen_binary_accuracy"], metrics["qwen_typed_accuracy"]],
        ),
        (
            "Llama-3.2-3B",
            ORANGE,
            "s",
            [metrics["llama_binary_accuracy"], metrics["llama_typed_accuracy"]],
        ),
    ]
    differences = [
        metrics["qwen_minus_llama_binary"],
        metrics["qwen_minus_llama_typed"],
    ]
    rows: list[dict] = []

    fig, (ax_accuracy, ax_difference) = plt.subplots(
        1,
        2,
        figsize=(6.95, 2.15),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )
    for label, color, marker, values in series:
        estimates = np.asarray([value["estimate"] for value in values])
        low = estimates - np.asarray([value["ci_low"] for value in values])
        high = np.asarray([value["ci_high"] for value in values]) - estimates
        ax_accuracy.plot(x, estimates, color=color, linewidth=1.35, zorder=2)
        ax_accuracy.errorbar(
            x,
            estimates,
            yerr=[low, high],
            fmt=marker,
            color=color,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=6.2,
            capsize=2.5,
            linewidth=1.25,
            zorder=3,
        )
        for condition, value in zip(conditions, values, strict=True):
            rows.append(
                {
                    "panel": "accuracy",
                    "checkpoint": label,
                    "metric": condition,
                    **value,
                }
            )

    ax_accuracy.set_xticks(x, conditions)
    ax_accuracy.set_xlim(-0.22, 1.22)
    ax_accuracy.set_ylim(0.35, 0.72)
    ax_accuracy.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_accuracy.set_ylabel("Accuracy (95% CI)", fontsize=8)
    ax_accuracy.grid(axis="y", color=GRID, linewidth=0.55, zorder=0)
    ax_accuracy.spines[["top", "right"]].set_visible(False)
    ax_accuracy.tick_params(labelsize=7.2)
    ax_accuracy.text(-0.18, 0.705, "A", fontsize=9, fontweight="bold")

    y = np.arange(2, dtype=float)
    for yi, condition, metric in zip(y, conditions, differences, strict=True):
        estimate = metric["estimate"]
        resolved = metric["ci_low"] > 0 or metric["ci_high"] < 0
        ax_difference.errorbar(
            estimate,
            yi,
            xerr=[[estimate - metric["ci_low"]], [metric["ci_high"] - estimate]],
            fmt="o",
            color=INK,
            markerfacecolor=INK if resolved else "white",
            markeredgecolor=INK,
            markersize=5.8,
            capsize=2.5,
            linewidth=1.25,
            zorder=3,
        )
        ax_difference.text(
            metric["ci_high"] + 0.012,
            yi,
            f"{estimate * 100:+.2f} pp",
            va="center",
            ha="left",
            fontsize=7.1,
            color=INK,
        )
        rows.append(
            {
                "panel": "paired_difference",
                "checkpoint": "Qwen minus Llama",
                "metric": condition,
                **metric,
            }
        )
    ax_difference.axvline(0, color="#777777", linewidth=0.9, linestyle="--")
    ax_difference.set_xlim(-0.075, 0.245)
    ax_difference.set_ylim(-0.55, 1.45)
    ax_difference.set_yticks(y, conditions)
    ax_difference.invert_yaxis()
    ax_difference.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_difference.set_xlabel("Qwen minus Llama (95% CI)", fontsize=8)
    ax_difference.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax_difference.spines[["top", "right", "left"]].set_visible(False)
    ax_difference.tick_params(axis="y", length=0, labelsize=7.2)
    ax_difference.tick_params(axis="x", labelsize=7.2)
    ax_difference.text(-0.07, -0.40, "B", fontsize=9, fontweight="bold")

    handles = [
        Line2D([0], [0], color=BLUE, marker="o", linewidth=1.3, label="Qwen2.5-7B"),
        Line2D([0], [0], color=ORANGE, marker="s", linewidth=1.3, label="Llama-3.2-3B"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.39, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.2,
        handlelength=1.7,
        columnspacing=1.2,
    )
    hashes = save(fig, stem)
    plt.close(fig)
    return rows, hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provenance-verdict", type=Path, required=True)
    parser.add_argument("--ranking-decision", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-coling-reconstruction-20261008",
        }
    )

    verdict = load_json(args.provenance_verdict)
    ranking = load_json(args.ranking_decision)
    provenance_rows, provenance_hashes = provenance_reversal(
        verdict, args.output_dir / "provenance_sign_reversal"
    )
    ranking_rows, ranking_hashes = metric_separation(
        ranking, args.output_dir / "pairwise_fullset_separation"
    )

    provenance = {
        "inputs": {
            str(args.provenance_verdict): sha256(args.provenance_verdict),
            str(args.ranking_decision): sha256(args.ranking_decision),
        },
        "figures": {
            "provenance_sign_reversal": {
                "rows": provenance_rows,
                "output_sha256": provenance_hashes,
            },
            "pairwise_fullset_separation": {
                "rows": ranking_rows,
                "output_sha256": ranking_hashes,
            },
        },
        "claim_boundary": (
            "Named-checkpoint behavioral contrasts only; no model-family law, "
            "internal mechanism, or natural-benchmark ranking claim."
        ),
    }
    record = args.output_dir / "reconstructed_main_figures_provenance.json"
    record.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
