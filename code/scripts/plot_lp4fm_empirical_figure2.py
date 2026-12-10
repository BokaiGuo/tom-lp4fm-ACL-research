#!/usr/bin/env python3
"""Render the frozen-composition evidence figure from audited matrices.

Scientific question:
Does the observed response for held-out compounds systematically deviate
from the additive prediction obtained from frozen primitive costs?

The figure uses three panels:
- Panel A: Paired estimate plot (frozen additive vs. observed compound)
- Panel B: Horizontal interval plot (independent held-out residual)
- Panel C: Claim-bearing predictor error comparison (additive, average saturation,
  weakest-link); control predictors remain in the appendix artifact.

Calibrated against same-subfield papers (see figure_calibration.md):
- PNAS LLM ToM evaluation (Baker et al., 2024) - horizontal uncertainty display
- HI-TOM (Wu et al., 2023) - grouped bars with direct labels
- Multi-ToM (2024) - standard grouped comparison

No values are entered by hand in the rendering layer.
All displayed values are read from audited CSV/JSON data sources.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "results" / "oral_readiness_pack_20260707"
OUT = PACK / "lp4fm_empirical_figure2_20260805"
PAPER_OUT = ROOT / "paper" / "lp4fm2026" / "figures"

INK = "#1F2933"
MUTED = "#66737D"
GRID = "#D9E0E4"
BLUE = "#356FA8"
TEAL = "#007C6C"
RED = "#B94752"
COLORS = ["#356FA8", "#C47A16", "#007C6C", "#7B61A8"]

# Final-size typography for the 178 mm vector export.
TEXT_SIZE = 9.0
TICK_SIZE = 7.4
LABEL_SIZE = 8.2
LEGEND_SIZE = 6.4


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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
    ax.text(-0.035, 1.035, value, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.6, fontweight="bold", color=INK)


def form_legend_handles() -> list[Line2D]:
    labels = ["global / reportative", "local / reportative",
              "global / factive", "local / factive"]
    return [
        Line2D([0], [0], color=color, marker="o", markerfacecolor=color,
               markeredgecolor="white", markersize=4.0, linewidth=1.1, label=label)
        for color, label in zip(COLORS, labels, strict=True)
    ]


def estimate_legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color=INK, marker="o", markerfacecolor="white",
               markeredgecolor=INK, markersize=4.2, linewidth=1.0,
               label="frozen additive"),
        Line2D([0], [0], color=INK, marker="o", markerfacecolor=INK,
               markeredgecolor=INK, markersize=4.2, linewidth=1.0,
               label="observed compound"),
    ]


def load_data() -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    holdout = read_csv(PACK / "stage51_accessibility_budget_holdout_20260804" / "audit" / "stage51_accessibility_budget_prediction_matrix.csv")
    independent = read_csv(PACK / "stage52_independent_saturation_20260804" / "audit" / "stage52_independent_saturation_matrix.csv")
    predictions = read_csv(PACK / "stage51_accessibility_budget_holdout_20260804" / "saturation_model" / "stage51_saturation_model_predictions.csv")
    required = {
        "holdout": {"held_out_form", "actual_mean", "predicted_mean", "mean_residual"},
        "independent": {"predicate", "mean_saturation_residual", "saturation_ci_low", "saturation_ci_high"},
        "predictions": {"held_out_form", "model", "mae"},
    }
    for name, rows in (("holdout", holdout), ("independent", independent), ("predictions", predictions)):
        if not rows or not required[name].issubset(rows[0]):
            raise ValueError(f"missing required columns in {name} source matrix")
    return holdout, independent, predictions


def draw_paired_estimates(ax, rows: list[dict[str, str]]) -> None:
    letter(ax, "A")
    style_axis(ax, grid_axis="x")
    names = {
        "passive_global_reportative": "global / reportative",
        "passive_local_reportative": "local / reportative",
        "passive_global_factive": "global / factive",
        "passive_local_factive": "local / factive",
    }
    rows = list(reversed(rows))
    y_positions = np.arange(len(rows))
    values = [float(row[column]) for row in rows for column in ("predicted_mean", "actual_mean")]
    for yi, row in zip(y_positions, rows, strict=True):
        additive = float(row["predicted_mean"])
        observed = float(row["actual_mean"])
        ax.plot([additive, observed], [yi, yi], color="#8B989F", linewidth=1.2,
                alpha=0.8, zorder=1, solid_capstyle="round")
        ax.scatter(additive, yi, s=43, facecolor="white", edgecolor=INK,
                   linewidth=1.15, zorder=3)
        ax.scatter(observed, yi, s=47, facecolor=INK, edgecolor="white",
                   linewidth=0.65, zorder=4)
    ax.axhline(0, color=GRID, linewidth=0.75, zorder=0)
    span = max(values) - min(values)
    ax.set_xlim(min(values) - 0.12 * span, max(values) + 0.12 * span)
    ax.set_ylim(-0.55, len(rows) - 0.25)
    ax.set_yticks(y_positions, [names[row["held_out_form"]] for row in rows])
    ax.set_xlabel("response score ($S$)", fontsize=LABEL_SIZE, labelpad=4)
    ax.tick_params(axis="x", labelsize=TICK_SIZE, length=2.0, width=0.55, pad=2.2)
    ax.tick_params(axis="y", labelsize=TICK_SIZE, length=0, pad=4)
    ax.grid(axis="x", color=GRID, linewidth=0.42, zorder=0)


def draw_independent_residual(ax, rows: list[dict[str, str]]) -> None:
    letter(ax, "B")
    style_axis(ax, grid_axis="x")
    rows = list(reversed(rows))
    y = np.arange(len(rows))
    for yi, row in zip(y, rows, strict=True):
        mean = float(row["mean_saturation_residual"])
        low = float(row["saturation_ci_low"])
        high = float(row["saturation_ci_high"])
        ax.errorbar(mean, yi, xerr=[[mean - low], [high - mean]], fmt="o", color=TEAL,
                    markerfacecolor="white", markeredgecolor=TEAL, markeredgewidth=1.2,
                    markersize=6.5, capsize=1.95, linewidth=1.2, zorder=3)
    ax.axvline(0, color=MUTED, linewidth=0.75, linestyle=(0, (3, 2)), zorder=1)
    ax.set_ylim(-0.55, len(rows) - 0.25)
    ax.set_yticks(y, [row["predicate"] for row in rows])
    lo = min(0.0, *(float(row["saturation_ci_low"]) for row in rows))
    hi = max(0.0, *(float(row["saturation_ci_high"]) for row in rows))
    span = max(hi - lo, 1.0)
    ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
    ax.set_xlabel("compound minus additive ($S$)", fontsize=LABEL_SIZE, labelpad=4)
    ax.tick_params(axis="x", labelsize=TICK_SIZE, length=2.0, width=0.55, pad=2.2)
    ax.tick_params(axis="y", labelsize=TICK_SIZE, length=0, pad=4)
    ax.grid(axis="x", color=GRID, linewidth=0.42, zorder=0)


def draw_predictor_error(ax, predictions: list[dict[str, str]]) -> None:
    letter(ax, "C")
    style_axis(ax, grid_axis="x")
    display_names = {
        "no_voice": "no voice cost", "additive": "additive",
        "average": "average saturation", "weakest_link": "weakest-link",
        "wrong_max": "wrong extreme",
    }
    # Keep the main display focused on the composition alternatives named in
    # the claim. The no-voice and wrong-extreme controls remain in the emitted
    # data artifact and appendix, but do not compete for main-figure space.
    order = ["additive", "average", "weakest_link"]
    form_order = [
        "passive_global_reportative", "passive_local_reportative",
        "passive_global_factive", "passive_local_factive",
    ]
    form_colors = dict(zip(form_order, COLORS, strict=True))
    values = {
        (row["model"], row["held_out_form"]): float(row["mae"])
        for row in predictions
    }
    y = np.arange(len(order))[::-1]
    offsets = np.linspace(0.18, -0.18, len(form_order))
    for model, yi in zip(order, y, strict=True):
        model_values = [values[(model, form)] for form in form_order]
        ax.plot([min(model_values), max(model_values)], [yi, yi], color="#C9D2D7",
                linewidth=1.35, zorder=1, solid_capstyle="round")
        for form, offset, color in zip(form_order, offsets, form_colors.values(), strict=True):
            value = values[(model, form)]
            ax.scatter(value, yi + offset, s=24, color=color, edgecolor="white",
                       linewidth=0.5, zorder=3)
        ax.scatter(float(np.mean(model_values)), yi, marker="D", s=24,
                   facecolor="white", edgecolor=INK, linewidth=0.8, zorder=4)
    ax.set_ylim(-0.55, len(order) - 0.25)
    ax.set_yticks(y, [display_names[model] for model in order])
    all_values = list(values.values())
    lo = min(all_values)
    hi = max(all_values)
    span = hi - lo
    ax.set_xlim(lo - 0.28 * span, hi + 0.28 * span)
    ax.set_xlabel("mean absolute error", fontsize=LABEL_SIZE, labelpad=4)
    ax.tick_params(axis="x", labelsize=TICK_SIZE, length=2.0, width=0.55, pad=2.2)
    ax.tick_params(axis="y", labelsize=TICK_SIZE, length=0, pad=4)
    ax.grid(axis="x", color=GRID, linewidth=0.42, zorder=0)
    ax.legend(handles=form_legend_handles(), loc="lower center",
              bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False,
              fontsize=LEGEND_SIZE, handletextpad=0.3, columnspacing=0.8,
              borderaxespad=0.0)


def main() -> None:
    holdout, independent, predictions = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / "figure_empirical_evidence_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["panel", "object", "observed_response", "additive_prediction", "residual",
                         "ci_low", "ci_high", "mae", "model", "source_file"])
        for row in holdout:
            writer.writerow(["a", row["held_out_form"], row["actual_mean"], row["predicted_mean"],
                             row["mean_residual"], "", "", "", "",
                             "stage51_accessibility_budget_prediction_matrix.csv"])
        for row in independent:
            writer.writerow(["b", row["predicate"], "", "", row["mean_saturation_residual"],
                             row["saturation_ci_low"], row["saturation_ci_high"], "", "",
                             "stage52_independent_saturation_matrix.csv"])
        for row in predictions:
            writer.writerow(["c", f"{row['held_out_form']}:{row['model']}", "", "", "", "", "",
                             row["mae"], row["model"],
                             "stage51_saturation_model_predictions.csv"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": TEXT_SIZE, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": 0.65,
    })

    fig = plt.figure(figsize=(178 / 25.4, 88 / 25.4), facecolor="white")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.10], hspace=0.72)
    upper = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.38)
    ax_paired = fig.add_subplot(upper[0, 0])
    ax_residual = fig.add_subplot(upper[0, 1])
    ax_error = fig.add_subplot(outer[1, 0])

    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.09, top=0.88)

    draw_paired_estimates(ax_paired, holdout)
    draw_independent_residual(ax_residual, independent)
    draw_predictor_error(ax_error, predictions)

    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 400})):
        fig.savefig(OUT / f"figure_empirical_evidence.{suffix}", bbox_inches="tight", pad_inches=0.025, **kwargs)
        fig.savefig(PAPER_OUT / f"figure_empirical_evidence.{suffix}", bbox_inches="tight", pad_inches=0.025, **kwargs)

    plt.close(fig)


if __name__ == "__main__":
    main()
