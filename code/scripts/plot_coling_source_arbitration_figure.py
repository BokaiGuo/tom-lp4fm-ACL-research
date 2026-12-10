#!/usr/bin/env python3
"""Render the COLING main figure from frozen audited results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
PAPER_OUT = ROOT / "paper" / "coling2027" / "figures"
DATA_OUT = ROOT / "results" / "coling2027" / "main_figure"
ORIGINAL = ROOT / "results" / "oral_readiness_pack_20260707" / "stage48_same_item_topology_20260804" / "audit" / "stage48_same_item_topology_matrix.csv"
REPLICATION = ROOT / "results" / "coling2027" / "stage58_independent_topology_20260930" / "audit" / "stage58_independent_topology_matrix.csv"
PACK = ROOT / "results" / "oral_readiness_pack_20260707"

INK = "#1F2933"
MUTED = "#66737D"
GRID = "#D9E0E4"
BLUE = "#356FA8"
ORANGE = "#C47A16"
TEAL = "#007C6C"
SLATE = "#85929B"
PALE_BLUE = "#EAF1F7"
PALE_ORANGE = "#FBF0DF"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def panel_letter(ax, letter: str) -> None:
    ax.text(-0.06, 1.06, letter, transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", color=INK, ha="left", va="bottom")


def draw_source_schematic(ax) -> None:
    panel_letter(ax, "A")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.93, "Same world and candidates", fontsize=8.0,
            fontweight="bold", color=INK, va="top")

    ax.add_patch(plt.Rectangle((0.02, 0.60), 0.42, 0.19, facecolor=PALE_ORANGE,
                               edgecolor=ORANGE, linewidth=0.9))
    ax.text(0.04, 0.745, "Description", fontsize=7.0, fontweight="bold",
            color=ORANGE, va="top")
    ax.text(0.04, 0.665, "promotes\ncompetitor", fontsize=6.5, color=INK,
            va="center", linespacing=1.0)

    ax.add_patch(plt.Rectangle((0.56, 0.60), 0.42, 0.19, facecolor=PALE_BLUE,
                               edgecolor=BLUE, linewidth=0.9))
    ax.text(0.58, 0.745, "Final question", fontsize=7.0, fontweight="bold",
            color=BLUE, va="top")
    ax.text(0.58, 0.665, "specifies\nqueried belief", fontsize=6.5, color=INK,
            va="center", linespacing=1.0)
    ax.annotate("", xy=(0.55, 0.695), xytext=(0.45, 0.695),
                arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0})

    candidates = [
        ("queried\nbelief", BLUE), ("reality", TEAL),
        ("other\nagent", ORANGE), ("distractor", SLATE),
    ]
    xs = np.linspace(0.10, 0.90, len(candidates))
    for x, (label, color) in zip(xs, candidates, strict=True):
        ax.scatter(x, 0.38, s=210, facecolor="white", edgecolor=color,
                   linewidth=1.4, zorder=3)
        ax.text(x, 0.38, label, fontsize=6.1, color=color, ha="center",
                va="center", fontweight="bold", linespacing=0.92)
    ax.plot([0.10, 0.90], [0.38, 0.38], color=GRID, linewidth=1.0, zorder=0)
    ax.text(0.50, 0.19, "margin = query-specified belief\n− strongest typed competitor",
            fontsize=6.5, color=INK, ha="center", va="center", linespacing=1.15)
    ax.text(0.50, 0.07, "Language changes the competition; the event does not.",
            fontsize=7.1, color=MUTED, ha="center", va="center")


def topology_values() -> tuple[np.ndarray, np.ndarray]:
    original = {row["linguistic_axis"]: row for row in read_csv(ORIGINAL)}
    replication = {row["linguistic_axis"]: row for row in read_csv(REPLICATION)}
    axes = ["description_order", "coreference_pronoun_ambiguity", "negation_evidential_wording"]
    values = np.asarray([
        [float(original[key]["mean_composite_minus_single"]),
         float(replication[key]["mean_joint_minus_average_single"])]
        for key in axes
    ])
    passed = np.asarray([[True, bool(int(replication[key]["replication_pass"]))] for key in axes])
    return values, passed


def draw_replication(ax) -> None:
    panel_letter(ax, "B")
    values, passed = topology_values()
    cmap = LinearSegmentedColormap.from_list("typed", ["#4A7BA7", "#F7F8F9", "#B85C50"])
    sns.heatmap(values, ax=ax, cmap=cmap, center=0, vmin=-2.5, vmax=7.5,
                annot=True, fmt="+.2f", annot_kws={"fontsize": 7.5},
                linewidths=1.2, linecolor="white", cbar=False,
                xticklabels=["Original\n$n=30$", "Independent\n$n=40$"],
                yticklabels=["Order", "Reference", "Neg. / evid."])
    for text, value in zip(ax.texts[-values.size:], values.ravel(), strict=True):
        text.set_color("white" if abs(value) > 3 else INK)
    ax.text(1.82, 1.50, "×", color="#A13D45", fontsize=12, fontweight="bold",
            ha="center", va="center")
    ax.set_xlabel("mean typed interaction $\\Gamma$", fontsize=7.2, labelpad=5)
    ax.set_ylabel("")
    ax.tick_params(axis="both", length=0, labelsize=7.0, pad=3)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)


def checkpoint_rows() -> list[dict[str, float | str]]:
    sources = [
        ("Qwen2.5-7B Instruct", PACK / "stage52_independent_saturation_20260804" / "audit" / "stage52_independent_saturation_decision.json"),
        ("Qwen3-8B", PACK / "qwen3_8b_independent_saturation_replication_20260804" / "audit" / "stage52_independent_saturation_decision.json"),
        ("Qwen2.5-7B Base", PACK / "qwen25_7b_base_independent_saturation_replication_20260805" / "audit" / "stage52_independent_saturation_decision.json"),
        ("Llama-3.1-8B Instruct", PACK / "llama31_8b_instruct_independent_saturation_replication_20260807" / "audit" / "stage52_independent_saturation_decision.json"),
    ]
    rows = []
    for model, path in sources:
        residual = read_json(path)["pooled_saturation_residual"]
        rows.append({"model": model,
                     "mean": float(residual.get("mean", residual.get("mean_residual"))),
                     "low": float(residual["ci_low"]),
                     "high": float(residual["ci_high"])})
    return rows


def draw_checkpoint_boundary(ax) -> None:
    panel_letter(ax, "C")
    rows = list(reversed(checkpoint_rows()))
    y = np.arange(len(rows))
    for yi, row in zip(y, rows, strict=True):
        focal = row["model"] == "Qwen2.5-7B Instruct"
        color = TEAL if focal else SLATE
        mean, low, high = float(row["mean"]), float(row["low"]), float(row["high"])
        if focal:
            ax.axhspan(yi - 0.34, yi + 0.34, color="#EDF5F2", zorder=0)
        ax.errorbar(mean, yi, xerr=[[mean - low], [high - mean]], fmt="o",
                    color=color, markerfacecolor=color if focal else "white",
                    markeredgecolor=color, markeredgewidth=1.1, markersize=5.2,
                    linewidth=1.1, capsize=1.6, zorder=3)
    ax.axvline(0, color=MUTED, linewidth=0.75, linestyle=(0, (3, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels([])
    display = {
        "Qwen2.5-7B Instruct": "Qwen2.5-7B\nInstruct",
        "Qwen3-8B": "Qwen3-8B",
        "Qwen2.5-7B Base": "Qwen2.5-7B\nBase",
        "Llama-3.1-8B Instruct": "Llama-3.1-8B\nInstruct",
    }
    for yi, row in zip(y, rows, strict=True):
        ax.text(-2.82, yi, display[str(row["model"])], fontsize=6.1, color=INK,
                ha="left", va="center", linespacing=0.9)
    ax.set_xlim(-3.0, 5.7)
    ax.set_xlabel("compound residual $S$ (95% CI)", fontsize=7.2, labelpad=5)
    ax.tick_params(axis="x", labelsize=6.8, length=2, width=0.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.45, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK)


def main() -> None:
    PAPER_OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 3, figsize=(178 / 25.4, 67 / 25.4),
                             gridspec_kw={"width_ratios": [1.08, 0.92, 1.18]})
    fig.subplots_adjust(left=0.035, right=0.99, bottom=0.16, top=0.90, wspace=0.50)
    draw_source_schematic(axes[0])
    draw_replication(axes[1])
    draw_checkpoint_boundary(axes[2])

    values, passed = topology_values()
    with (DATA_OUT / "figure_source_arbitration_data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["panel", "row", "original", "independent", "independent_pass", "source"])
        for label, vals, flags in zip(("description_order", "reference_form", "negation_evidence"), values, passed, strict=True):
            writer.writerow(["B", label, vals[0], vals[1], int(flags[1]), f"{ORIGINAL};{REPLICATION}"])
        for row in checkpoint_rows():
            writer.writerow(["C", row["model"], row["mean"], row["low"], row["high"], "stage52 decision JSONs"])

    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 400})):
        fig.savefig(PAPER_OUT / f"figure_source_arbitration.{suffix}",
                    bbox_inches="tight", pad_inches=0.025, **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
