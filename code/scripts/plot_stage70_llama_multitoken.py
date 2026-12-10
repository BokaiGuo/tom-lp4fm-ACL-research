#!/usr/bin/env python3
"""Render standalone Stage 70 source-gap and topology diagnostics."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


BLUE = "#0072B2"
ORANGE = "#D55E00"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "tom-stage70-llama-multitoken",
    }
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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
        metadata={"Software": "ToM Stage 70 Llama multi-token audit"},
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--topology", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    if "paper" in out.parts:
        raise ValueError("research-only figures must not write into a manuscript directory")

    summary_rows = read_csv(Path(args.summary))
    if len(summary_rows) != 1:
        raise ValueError("expected one Stage 70 summary row")
    row = summary_rows[0]
    rates = np.asarray(
        [
            float(row["matched_single_hidden_wrong_source_rate"]),
            float(row["full_sequence_hidden_wrong_source_rate"]),
        ]
    )
    lows = np.asarray(
        [
            float(row["matched_single_hidden_ci_low"]),
            float(row["full_sequence_hidden_ci_low"]),
        ]
    )
    highs = np.asarray(
        [
            float(row["matched_single_hidden_ci_high"]),
            float(row["full_sequence_hidden_ci_high"]),
        ]
    )
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    x = np.arange(2)
    ax.errorbar(
        x,
        rates,
        yerr=np.vstack([rates - lows, highs - rates]),
        fmt="o",
        markersize=6,
        color=BLUE,
        capsize=4,
        linewidth=1.5,
    )
    ax.set_xticks(x, ["Single token", "Full two-token\nsequence"])
    ax.set_ylabel("Binary-correct, typed-wrong rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, max(highs) * 1.20)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for index, value in enumerate(rates):
        horizontal_offset = 9 if index == 0 else -9
        ax.annotate(
            f"{100 * value:.1f}%",
            (index, value),
            xytext=(horizontal_offset, 0),
            textcoords="offset points",
            ha="left" if index == 0 else "right",
            va="center",
            fontsize=8,
        )
    save(fig, out / "stage70_source_gap_by_interface")

    topology_rows = read_csv(Path(args.topology))
    labels = {
        "description_order": "Description order",
        "coreference_pronoun_ambiguity": "Reference form",
        "negation_evidential_wording": "Negation/evidence",
    }
    topology_rows.sort(key=lambda item: list(labels).index(item["linguistic_axis"]))
    y = np.arange(len(topology_rows))
    single = np.asarray([float(item["matched_single_gamma"]) for item in topology_rows])
    single_low = np.asarray([float(item["matched_single_ci_low"]) for item in topology_rows])
    single_high = np.asarray([float(item["matched_single_ci_high"]) for item in topology_rows])
    full = np.asarray([float(item["full_sequence_gamma"]) for item in topology_rows])
    full_low = np.asarray([float(item["full_sequence_ci_low"]) for item in topology_rows])
    full_high = np.asarray([float(item["full_sequence_ci_high"]) for item in topology_rows])
    fig, ax = plt.subplots(figsize=(4.8, 2.7), constrained_layout=True)
    offset = 0.11
    ax.errorbar(
        single,
        y - offset,
        xerr=np.vstack([single - single_low, single_high - single]),
        fmt="D",
        markerfacecolor="white",
        color=BLUE,
        capsize=3,
        label="Single token",
    )
    ax.errorbar(
        full,
        y + offset,
        xerr=np.vstack([full - full_low, full_high - full]),
        fmt="o",
        markerfacecolor=ORANGE,
        color=ORANGE,
        capsize=3,
        label="Full two-token sequence",
    )
    ax.axvline(0, color="#666666", linestyle="--", linewidth=0.9)
    ax.set_yticks(y, [labels[item["linguistic_axis"]] for item in topology_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Typed-topology interaction (95% world-bootstrap CI)")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        borderaxespad=0,
    )
    save(fig, out / "stage70_topology_by_interface")

    print(out / "stage70_source_gap_by_interface.png")
    print(out / "stage70_topology_by_interface.png")


if __name__ == "__main__":
    main()
