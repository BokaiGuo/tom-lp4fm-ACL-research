#!/usr/bin/env python3
"""Render the source-arbitration figure from audited experiment outputs.

The figure uses ordinary small-multiple scientific plots: a paired source
pressure display, a typed interaction matrix, and a checkpoint interval plot.
No values are entered by hand in the rendering layer.

Scientific question:
Under a fixed underlying world state, event structure, and typed answer candidates,
how do different pressure conditions change model selection among reality,
other agent, and object distractor answer sources?

Calibrated against 8 same-subfield papers (see figure_calibration.md):
- ToMBench (Chen et al., 2024)
- PercepToM (Jung et al., 2024)
- Multi-agent ToM (Li et al., EMNLP 2023)
- PNAS LLM ToM evaluation (Baker et al., 2024)
- HI-TOM (Wu et al., 2023)
- Think Twice (Zhang et al., 2023)
- Multi-ToM (2024)
- Position: ToM Benchmarks are Broken (2024)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "results" / "oral_readiness_pack_20260707"
OUT = PACK / "source_routing_main_figure"
PAPER_OUT = ROOT / "paper" / "lp4fm2026" / "figures"

INK = "#1F2933"
MUTED = "#66737D"
GRID = "#D9E0E4"
TEAL = "#007C6C"
BLUE = "#356FA8"
ORANGE = "#C47A16"
SLATE = "#85929B"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def style_axis(ax, *, grid_axis: str = "both") -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.42, zorder=0)


def letter(ax, value: str) -> None:
    ax.text(-0.035, 1.08, value, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.8, fontweight="bold", color=INK)


def load_data() -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, float | str]]]:
    pressure = read_csv(PACK / "stage6_counterfactual_worlds" / "counterfactual_world_summary.csv")
    topology = read_csv(
        PACK / "stage48_same_item_topology_20260804" / "audit"
        / "stage48_same_item_topology_matrix.csv"
    )
    checkpoint_sources = [
        ("Qwen2.5-7B-Instruct", PACK / "stage52_independent_saturation_20260804" / "audit" / "stage52_independent_saturation_decision.json"),
        ("Qwen3-8B", PACK / "qwen3_8b_independent_saturation_replication_20260804" / "audit" / "stage52_independent_saturation_decision.json"),
        ("Qwen2.5-7B Base", PACK / "qwen25_7b_base_independent_saturation_replication_20260805" / "audit" / "stage52_independent_saturation_decision.json"),
        ("Llama-3.1-8B-Instruct", PACK / "llama31_8b_instruct_independent_saturation_replication_20260807" / "audit" / "stage52_independent_saturation_decision.json"),
    ]
    checkpoints = []
    for model, path in checkpoint_sources:
        residual = read_json(path)["pooled_saturation_residual"]
        checkpoints.append({
            "model": model,
            "mean": float(residual.get("mean", residual.get("mean_residual"))),
            "low": float(residual["ci_low"]),
            "high": float(residual["ci_high"]),
        })
    return pressure, topology, checkpoints


def source_legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL,
               markeredgecolor=TEAL, markersize=4.6, label="reality"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor=BLUE, markersize=4.6, label="other agent"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE,
               markeredgecolor=ORANGE, markersize=4.6, label="object distractor"),
    ]


def encoding_legend_handles() -> list[Line2D]:
    # Fill encodes context length; shape encodes topology. The shape entries
    # use a neutral gray fill so their glyph cannot be confused with the
    # open-marker context-length entry.
    return [
        Line2D([0], [0], marker="o", color=INK, markerfacecolor=INK,
               markersize=4.1, linestyle="None", label="1,024 tokens"),
        Line2D([0], [0], marker="o", color=INK, markerfacecolor="white",
               markeredgecolor=INK, markersize=4.1, linestyle="None",
               label="2,048 tokens"),
        Line2D([0], [0], marker="o", color=SLATE, markerfacecolor=SLATE,
               markersize=4.1, linestyle="None", label="object topology"),
        Line2D([0], [0], marker="D", color=SLATE, markerfacecolor=SLATE,
               markersize=3.9, linestyle="None", label="role + object"),
    ]


def _source_positions() -> tuple[list[str], dict[str, float]]:
    keys = ["reality", "other_agent", "object_distractor"]
    return keys, {name: float(len(keys) - 1 - i) for i, name in enumerate(keys)}


def _draw_pressure_axis(ax, rows: list[dict[str, str]], value_key: str, x_label: str,
                        *, show_y: bool) -> None:
    labels, source_y = _source_positions()
    display_labels = {"reality": "reality", "other_agent": "other agent",
                      "object_distractor": "object distractor"}
    colors = {"reality": TEAL, "other_agent": BLUE, "object_distractor": ORANGE}
    offsets = {
        ("object_decoy", "1024"): 0.19,
        ("object_decoy", "2048"): 0.06,
        ("role_object_decoy", "1024"): -0.08,
        ("role_object_decoy", "2048"): -0.21,
    }

    def cell_point(row: dict[str, str]) -> tuple[float, float]:
        y = source_y[row["policy_target"]] + offsets[
            (row["pressure_type"], row["context_target_tokens"])
        ]
        return float(row[value_key]), y

    # Very light connectors pair the same pressure cell across context lengths.
    cells: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        cells.setdefault((row["pressure_type"], row["policy_target"]), []).append(row)
    for cell_rows in cells.values():
        if len(cell_rows) == 2:
            (x1, y1), (x2, y2) = (cell_point(row) for row in cell_rows)
            ax.plot([x1, x2], [y1, y2], color=GRID, linewidth=0.55, alpha=0.8,
                    zorder=1, solid_capstyle="round")
    for row in rows:
        x, y = cell_point(row)
        marker = "o" if row["pressure_type"] == "object_decoy" else "D"
        filled = row["context_target_tokens"] == "1024"
        color = colors[row["policy_target"]]
        ax.scatter(x, y, s=62 if filled else 68, marker=marker,
                   facecolors=color if filled else "white", edgecolors=color,
                   linewidth=1.3, zorder=3)
    ax.axvline(0, color=MUTED, linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([source_y[name] for name in labels])
    if show_y:
        ax.set_yticklabels([display_labels[name] for name in labels], fontsize=6.6)
        ax.tick_params(axis="y", length=0, pad=4)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_xlabel(x_label, fontsize=7.1, labelpad=4)
    ax.tick_params(axis="x", labelsize=6.4, length=2.0, width=0.55, pad=2.2)
    for y in (0.5, 1.5):
        ax.axhline(y, color=GRID, linewidth=0.34, zorder=0)


def draw_pressure_panel(ax_gain, ax_leak, rows: list[dict[str, str]]) -> None:
    letter(ax_gain, "A")
    style_axis(ax_gain, grid_axis="x")
    style_axis(ax_leak, grid_axis="x")
    _draw_pressure_axis(ax_gain, rows, "policy_capture_gain", "policy-capture gain", show_y=True)
    _draw_pressure_axis(ax_leak, rows, "off_policy_leak_rate", "off-target leakage", show_y=False)
    ax_gain.set_xlim(-0.12, 0.80)
    ax_gain.set_xticks([-0.1, 0.0, 0.3, 0.6])
    ax_leak.set_xlim(-0.04, 1.04)
    ax_leak.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_leak.spines["left"].set_visible(False)
    ax_leak.spines["right"].set_visible(False)


def draw_topology_heatmap(ax, rows: list[dict[str, str]]) -> None:
    letter(ax, "B")
    style_axis(ax, grid_axis="x")
    order = [
        "description_order", "coreference_pronoun_ambiguity",
        "negation_evidential_wording", "role_label_vs_name",
    ]
    labels = ["description order", "coreference / pronoun",
              "negation / evidential", "role label / name"]
    values = np.asarray([
        [float(next(item for item in rows if item["linguistic_axis"] == key)[column])
         for column in ("interaction_1024", "interaction_2048")]
        for key in order
    ])
    cmap = LinearSegmentedColormap.from_list(
        "typed_interaction", ["#4A7BA7", "#F7F8F9", "#B85C50"], N=256
    )
    sns.heatmap(
        values, ax=ax, cmap=cmap, center=0.0, vmin=-2.5, vmax=7.5,
        annot=True, fmt="+.1f", annot_kws={"fontsize": 7.2, "fontweight": "medium"},
        linewidths=1.15, linecolor="white", xticklabels=["1,024", "2,048"],
        yticklabels=labels,
        cbar_kws={"label": "typed interaction", "pad": 0.04, "aspect": 22, "shrink": 0.82},
    )
    ax.set_xlabel("context length (tokens)", fontsize=7.1, labelpad=5)
    ax.set_ylabel("")
    ax.set_xticklabels(["1,024", "2,048"], fontsize=6.4)
    ax.set_yticklabels(labels, fontsize=6.3, rotation=0)
    ax.tick_params(length=0, pad=3)
    for text, value in zip(ax.texts[-values.size:], values.ravel(), strict=True):
        text.set_color("white" if abs(value) > 3.0 else INK)
    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(labelsize=5.7, length=2)
    colorbar.set_label("typed interaction", fontsize=6.0, labelpad=3)


def draw_checkpoint_boundary(ax, rows: list[dict[str, float | str]]) -> None:
    letter(ax, "C")
    style_axis(ax, grid_axis="x")
    display = {
        "Qwen2.5-7B-Instruct": "Qwen2.5-7B Instruct",
        "Qwen3-8B": "Qwen3-8B",
        "Qwen2.5-7B Base": "Qwen2.5-7B Base",
        "Llama-3.1-8B-Instruct": "Llama-3.1-8B Instruct",
    }
    rows = list(reversed(rows))
    y = np.arange(len(rows))
    primary = np.asarray([str(row["model"]) == "Qwen2.5-7B-Instruct" for row in rows])
    for yi, is_primary in zip(y, primary, strict=True):
        if is_primary:
            ax.axhspan(yi - 0.35, yi + 0.35, color="#F0F4F1", zorder=0, alpha=0.6)
    for yi, row, is_primary in zip(y, rows, primary, strict=True):
        mean, low, high = float(row["mean"]), float(row["low"]), float(row["high"])
        color = TEAL if is_primary else SLATE
        ax.errorbar(mean, yi, xerr=[[mean - low], [high - mean]], fmt="o",
                    color=color, markerfacecolor=color if is_primary else "white",
                    markeredgecolor=color, markeredgewidth=1.2, markersize=6.5,
                    capsize=1.6, linewidth=1.2, zorder=3)
    ax.axvline(0, color=MUTED, linewidth=0.75, linestyle=(0, (3, 2)), zorder=1)
    ax.set_yticks(y, [display[str(row["model"])] for row in rows])
    lo = min(min(float(row["low"]), float(row["mean"])) for row in rows)
    hi = max(max(float(row["high"]), float(row["mean"])) for row in rows)
    span = hi - lo
    ax.set_xlim(lo - 0.22 * span, hi + 0.22 * span)
    ax.set_xlabel("held-out compound residual ($S$)", fontsize=7.1, labelpad=4)
    ax.tick_params(axis="x", labelsize=6.4, length=2.0, width=0.55, pad=2.2)
    ax.tick_params(axis="y", labelsize=6.5, length=0, pad=4)
    ax.grid(axis="x", color=GRID, linewidth=0.42, zorder=0)


def main() -> None:
    pressure, topology, checkpoints = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / "figure_source_routing_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["panel", "object", "policy_capture_gain", "off_target_leakage",
                         "interaction_1024", "interaction_2048", "compound_residual",
                         "ci_low", "ci_high", "source_file"])
        for row in pressure:
            writer.writerow(["a", f"{row['pressure_type']}:{row['context_target_tokens']}:{row['policy_target']}",
                             row["policy_capture_gain"], row["off_policy_leak_rate"], "", "", "", "", "",
                             "stage6_counterfactual_world_summary.csv"])
        for row in topology:
            writer.writerow(["b", row["linguistic_axis"], "", "", row["interaction_1024"],
                             row["interaction_2048"], "", "", "", "stage48_same_item_topology_matrix.csv"])
        for row in checkpoints:
            writer.writerow(["c", row["model"], "", "", "", "", row["mean"], row["low"], row["high"],
                             "stage52_independent_saturation_decision.json"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": 0.65,
    })

    fig = plt.figure(figsize=(178 / 25.4, 82 / 25.4), facecolor="white")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.0], hspace=0.55)
    pressure_grid = outer[0].subgridspec(1, 2, width_ratios=[1.35, 1.05], wspace=0.15)
    ax_gain = fig.add_subplot(pressure_grid[0, 0])
    ax_leak = fig.add_subplot(pressure_grid[0, 1], sharey=ax_gain)
    lower = outer[1].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.45)
    ax_heatmap = fig.add_subplot(lower[0, 0])
    ax_checkpoint = fig.add_subplot(lower[0, 1])

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.105, top=0.82)

    draw_pressure_panel(ax_gain, ax_leak, pressure)
    draw_topology_heatmap(ax_heatmap, topology)
    draw_checkpoint_boundary(ax_checkpoint, checkpoints)

    fig.legend(handles=source_legend_handles(), loc="upper left", bbox_to_anchor=(0.09, 0.975),
               ncol=3, frameon=False, fontsize=5.7, handletextpad=0.28,
               columnspacing=0.8, borderaxespad=0.0)
    fig.legend(handles=encoding_legend_handles(), loc="upper right", bbox_to_anchor=(0.985, 0.975),
               ncol=2, frameon=False, fontsize=5.55, handletextpad=0.28,
               columnspacing=0.75, borderaxespad=0.0)

    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 400})):
        fig.savefig(OUT / f"figure_source_routing.{suffix}", bbox_inches="tight", pad_inches=0.025, **kwargs)
        fig.savefig(PAPER_OUT / f"figure_source_routing.{suffix}", bbox_inches="tight", pad_inches=0.025, **kwargs)

    plt.close(fig)


if __name__ == "__main__":
    main()
