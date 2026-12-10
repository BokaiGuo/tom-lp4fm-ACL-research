#!/usr/bin/env python3
"""Create two internal publication-quality figures from Experiment 1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {"qwen25_7b_instruct": "#0072B2", "llama32_3b_instruct": "#D55E00"}
LABELS = {"qwen25_7b_instruct": "Qwen2.5-7B", "llama32_3b_instruct": "Llama-3.2-3B"}


def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def candidate_gap(report: dict, output: Path) -> None:
    models = list(report["models"])
    metrics = (
        ("pairwise_correct", "Pairwise accuracy"),
        ("full_set_correct", "Full-set accuracy"),
        ("hidden_failure", "Hidden failure (joint)"),
    )
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(5.4, 3.0), constrained_layout=True)
    offsets = (-0.10, 0.10)
    for offset, model in zip(offsets, models, strict=True):
        values, lows, highs = [], [], []
        for key, _ in metrics:
            item = report["models"][model]["prevalence"][key]
            values.append(item["estimate"])
            lows.append(item["estimate"] - item["ci_low"])
            highs.append(item["ci_high"] - item["estimate"])
        ax.errorbar(
            x + offset, values, yerr=np.asarray([lows, highs]), fmt="o",
            color=COLORS[model], label=LABELS[model], markersize=5,
            capsize=3, linewidth=1.2,
        )
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylabel("Proportion")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, output, "Figure_1_candidate_set_gap")


def rewrite_effects(report: dict, output: Path) -> None:
    models = list(report["models"])
    rows = (
        ("event_first_minus_belief_first", "Event-first − belief-first"),
        ("controlled_pronoun_minus_explicit_name", "Pronoun − explicit name"),
        ("order_by_reference_composition", "Order × reference residual"),
    )
    fig, ax = plt.subplots(figsize=(5.4, 3.25), constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    offsets = (0.08, -0.08)
    for offset, model in zip(offsets, models, strict=True):
        values, left, right = [], [], []
        for key, _ in rows:
            item = (
                report["models"][model]["order_by_reference_composition"]
                if key == "order_by_reference_composition"
                else report["models"][model]["language_primary"][key]
            )
            values.append(item["estimate"])
            left.append(item["estimate"] - item["ci_low"])
            right.append(item["ci_high"] - item["estimate"])
        ax.errorbar(
            values, y + offset, xerr=np.asarray([left, right]), fmt="o",
            color=COLORS[model], label=LABELS[model], markersize=5,
            capsize=3, linewidth=1.2,
        )
    ax.axvline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [label for _, label in rows])
    ax.set_xlabel("Change in audit vulnerability (log-probability)")
    ax.grid(axis="x", color="#E2E2E2", linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    # Keep the legend outside the data field: the interaction row spans almost
    # the full x-range, so an in-axes legend can visually mask an estimate.
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.0,
    )
    save(fig, output, "Figure_2_rewrite_effects")


def combined_main_figure(report: dict, output: Path) -> None:
    """Combine the two primary reader questions at true two-column size."""
    models = list(report["models"])
    fig, (ax_gap, ax_rewrite) = plt.subplots(
        1,
        2,
        figsize=(7.1, 2.55),
        gridspec_kw={"width_ratios": (1.0, 1.35)},
        constrained_layout=True,
    )

    metrics = (
        ("pairwise_correct", "Pairwise"),
        ("full_set_correct", "Full set"),
        ("hidden_failure", "Hidden failure"),
    )
    x = np.arange(len(metrics))
    offsets = (-0.10, 0.10)
    handles = []
    labels = []
    for offset, model in zip(offsets, models, strict=True):
        values, lows, highs = [], [], []
        for key, _ in metrics:
            item = report["models"][model]["prevalence"][key]
            values.append(item["estimate"])
            lows.append(item["estimate"] - item["ci_low"])
            highs.append(item["ci_high"] - item["estimate"])
        handle = ax_gap.errorbar(
            x + offset,
            values,
            yerr=np.asarray([lows, highs]),
            fmt="o",
            color=COLORS[model],
            markersize=4.5,
            capsize=2.5,
            linewidth=1.1,
        )
        handles.append(handle)
        labels.append(LABELS[model])
    ax_gap.set_xticks(x, [label for _, label in metrics])
    ax_gap.set_ylabel("Proportion")
    ax_gap.set_ylim(-0.02, 0.48)
    ax_gap.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax_gap.spines[["top", "right"]].set_visible(False)
    ax_gap.text(-0.16, 1.02, "a", transform=ax_gap.transAxes, fontweight="bold")

    rows = (
        ("event_first_minus_belief_first", "Event first − belief first"),
        ("controlled_pronoun_minus_explicit_name", "Pronoun − explicit name"),
        ("order_by_reference_composition", "Order × reference"),
    )
    y = np.arange(len(rows))[::-1]
    y_offsets = (0.08, -0.08)
    for offset, model in zip(y_offsets, models, strict=True):
        values, left, right = [], [], []
        for key, _ in rows:
            item = (
                report["models"][model]["order_by_reference_composition"]
                if key == "order_by_reference_composition"
                else report["models"][model]["language_primary"][key]
            )
            values.append(item["estimate"])
            left.append(item["estimate"] - item["ci_low"])
            right.append(item["ci_high"] - item["estimate"])
        ax_rewrite.errorbar(
            values,
            y + offset,
            xerr=np.asarray([left, right]),
            fmt="o",
            color=COLORS[model],
            markersize=4.5,
            capsize=2.5,
            linewidth=1.1,
        )
    ax_rewrite.axvline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax_rewrite.set_yticks(y, [label for _, label in rows])
    ax_rewrite.set_xlabel("Change in audit vulnerability (log-probability)")
    ax_rewrite.grid(axis="x", color="#E2E2E2", linewidth=0.6)
    ax_rewrite.spines[["top", "right", "left"]].set_visible(False)
    ax_rewrite.text(-0.23, 1.02, "b", transform=ax_rewrite.transAxes, fontweight="bold")

    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.055),
    )
    save(fig, output, "Figure_main_candidate_rewrite")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    report = json.loads(Path(args.input).read_text(encoding="utf-8"))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    style()
    candidate_gap(report, output)
    rewrite_effects(report, output)
    combined_main_figure(report, output)
    print(json.dumps({
        "decision": "synthetic_rewrite_figures_complete",
        "outputs": [
            str(output / "Figure_1_candidate_set_gap.png"),
            str(output / "Figure_1_candidate_set_gap.pdf"),
            str(output / "Figure_2_rewrite_effects.png"),
            str(output / "Figure_2_rewrite_effects.pdf"),
            str(output / "Figure_main_candidate_rewrite.png"),
            str(output / "Figure_main_candidate_rewrite.pdf"),
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
