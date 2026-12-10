#!/usr/bin/env python3
"""Render internal research figures for the missing-evidence closure analyses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


COLORS = {
    "Qwen2.5-7B-Instruct": "#0072B2",
    "Llama-3.2-3B-Instruct": "#D55E00",
}


def save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(
        stem.with_suffix(".svg"),
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"Date": None},
    )
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"Software": "ToM missing-evidence closure"},
    )


def provenance_figure(decision: dict, output: Path) -> None:
    models = decision["models"]
    labels = [model["model"].replace("-Instruct", "") for model in models]
    estimates = np.asarray(
        [model["metrics"]["agent_conditional_excess"]["estimate"] for model in models]
    )
    lows = np.asarray(
        [model["metrics"]["agent_conditional_excess"]["ci_low"] for model in models]
    )
    highs = np.asarray(
        [model["metrics"]["agent_conditional_excess"]["ci_high"] for model in models]
    )
    y = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(5.4, 2.35), constrained_layout=True)
    for index, model in enumerate(models):
        color = COLORS[model["model"]]
        filled = lows[index] > 0.05
        ax.errorbar(
            estimates[index],
            y[index],
            xerr=[[estimates[index] - lows[index]], [highs[index] - estimates[index]]],
            fmt="o",
            color=color,
            markerfacecolor=color if filled else "white",
            markersize=7,
            capsize=3,
            linewidth=1.4,
        )
    ax.axvline(0, color="#777777", linestyle="--", linewidth=0.9)
    ax.axvline(0.05, color="#999999", linestyle=":", linewidth=1.0)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Active-agent minus inactive-candidate capture\n(95% world-bootstrap CI)")
    ax.set_title("Source-provenance amplification is checkpoint-conditional", fontweight="bold")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, output / "Figure_1_provenance_discriminator")
    plt.close(fig)


def ranking_figure(decision: dict, output: Path) -> None:
    metrics = decision["metrics"]
    conditions = ("Binary", "Typed")
    x = np.arange(2)
    series = {
        "Qwen2.5-7B-Instruct": (
            metrics["qwen_binary_accuracy"],
            metrics["qwen_typed_accuracy"],
        ),
        "Llama-3.2-3B-Instruct": (
            metrics["llama_binary_accuracy"],
            metrics["llama_typed_accuracy"],
        ),
    }
    fig, ax = plt.subplots(figsize=(4.8, 3.0), constrained_layout=True)
    for model, values in series.items():
        estimates = [value["estimate"] for value in values]
        low = [value["estimate"] - value["ci_low"] for value in values]
        high = [value["ci_high"] - value["estimate"] for value in values]
        ax.plot(x, estimates, color=COLORS[model], linewidth=1.6, label=model)
        ax.errorbar(
            x,
            estimates,
            yerr=[low, high],
            fmt="o",
            color=COLORS[model],
            capsize=3,
            markersize=6,
        )
    ax.set_xticks(x, conditions)
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(0.32, 0.74)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Accuracy (95% world-bootstrap CI)")
    ax.set_title("Typed evaluation separates a binary near-tie", fontweight="bold")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    save(fig, output / "Figure_2_binary_typed_separation")
    plt.close(fig)


def generation_bridge_figure(decision: dict, output: Path) -> None:
    models = decision["models"]
    labels = [model["model"].replace("-Instruct", "") for model in models]
    metric_keys = (
        "generated_wrong_given_binary",
        "generated_wrong_given_high_margin_binary",
    )
    metric_labels = ("Binary-correct", "High-margin binary-correct")
    y = np.arange(len(models))
    offsets = (-0.12, 0.12)
    fig, ax = plt.subplots(figsize=(5.8, 2.7), constrained_layout=True)
    for metric_key, metric_label, offset in zip(metric_keys, metric_labels, offsets):
        for index, model in enumerate(models):
            metric = model["metrics"][metric_key]
            estimate = metric["estimate"]
            color = COLORS[model["model"]]
            marker = "o" if metric_key == metric_keys[0] else "s"
            ax.errorbar(
                estimate,
                y[index] + offset,
                xerr=[[estimate - metric["ci_low"]], [metric["ci_high"] - estimate]],
                fmt=marker,
                color=color,
                markerfacecolor=color if model["output_bridge_gate_pass"] else "white",
                markersize=6,
                capsize=3,
                linewidth=1.35,
                label=metric_label if index == 0 else None,
            )
    ax.axvline(0.05, color="#777777", linestyle=":", linewidth=1.0)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(
        "Generated wrong source conditional on sequence correctness\n"
        "(95% world-bootstrap CI)"
    )
    ax.set_title("Output-level bridge does not clear the two-model gate", fontweight="bold")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.text(
        0.99,
        0.04,
        "Filled markers = profile passes frozen gate",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color="#555555",
    )
    save(fig, output / "Figure_3_generation_bridge")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provenance-decision", required=True)
    parser.add_argument("--ranking-decision", required=True)
    parser.add_argument("--generation-decision")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-missing-evidence-closure-20261008",
        }
    )
    provenance = json.loads(Path(args.provenance_decision).read_text(encoding="utf-8"))
    ranking = json.loads(Path(args.ranking_decision).read_text(encoding="utf-8"))
    output = Path(args.output_dir)
    provenance_figure(provenance, output)
    ranking_figure(ranking, output)
    if args.generation_decision:
        generation = json.loads(Path(args.generation_decision).read_text(encoding="utf-8"))
        generation_bridge_figure(generation, output)


if __name__ == "__main__":
    main()
