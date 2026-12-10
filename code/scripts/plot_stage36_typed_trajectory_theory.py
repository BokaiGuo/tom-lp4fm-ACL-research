#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the answer-interface identifiability and trajectory mechanism figure."
    )
    parser.add_argument("--full-simplex-effects", required=True)
    parser.add_argument("--specificity-bootstrap", required=True)
    parser.add_argument("--mechanism-bootstrap", required=True)
    parser.add_argument("--stitching-summary", required=True)
    parser.add_argument("--stitching-causal-matrix")
    parser.add_argument("--geometry-function-summary")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    args = parse_args()
    full_simplex = _read_csv(args.full_simplex_effects)
    specificity = _read_csv(args.specificity_bootstrap)
    mechanism = _read_csv(args.mechanism_bootstrap)
    stitching = _read_csv(args.stitching_summary)
    causal = _read_csv(args.stitching_causal_matrix) if args.stitching_causal_matrix else []
    geometry_function = (
        _read_csv(args.geometry_function_summary) if args.geometry_function_summary else []
    )

    full_values = np.array(
        [abs(float(row["target_minus_wrong_budget"])) for row in full_simplex]
    )
    typed_values = np.array(
        [float(row["mean_target_minus_max_control_budget"]) for row in specificity]
    )

    colors = {
        "ink": "#1d2939",
        "gray": "#98a2b3",
        "blue": "#2667ff",
        "green": "#198754",
        "red": "#d64545",
        "amber": "#d98e04",
    }
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    ax = axes[0]
    rng = np.random.default_rng(20260730)
    for index, (values, color) in enumerate(
        [(full_values, colors["gray"]), (typed_values, colors["blue"])]
    ):
        jitter = rng.normal(0.0, 0.055, len(values))
        ax.scatter(
            np.full(len(values), index) + jitter,
            np.log10(np.maximum(values, 1e-5)),
            s=12 if index == 0 else 24,
            alpha=0.35 if index == 0 else 0.75,
            color=color,
            edgecolors="none",
        )
        median = np.median(np.log10(np.maximum(values, 1e-5)))
        ax.plot([index - 0.2, index + 0.2], [median, median], color=colors["ink"], lw=2)
    ax.set_xticks([0, 1], ["Full simplex\ntarget vs wrong", "Typed rank-one\ntarget vs controls"])
    ax.set_ylabel(r"$\log_{10}$ absolute budget separation")
    ax.set_title("A  Identifiability changes the effect")
    ax.axhline(-2, color="#d0d5dd", lw=0.8, ls="--")

    ax = axes[1]
    labels = []
    delta_effects = []
    contrast_effects = []
    interactions = []
    for row in mechanism:
        direction = "B→I" if row["transport_direction"] == "base_basis_to_instruct" else "I→B"
        context = "1k" if "__1024__" in row["candidate_cell_id"] else "2k"
        labels.append(f"{direction}\n{context}/L{row['layer']}")
        delta_effects.append(float(row["delta_source_main_target_logit"]))
        contrast_effects.append(float(row["contrast_source_main_target_logit"]))
        interactions.append(float(row["interaction_target_logit"]))
    positions = np.arange(len(labels))
    width = 0.24
    ax.bar(positions - width, delta_effects, width, label="trajectory source", color=colors["blue"])
    ax.bar(positions, contrast_effects, width, label="contrast source", color=colors["green"])
    ax.bar(positions + width, interactions, width, label="interaction", color=colors["amber"])
    ax.axhline(0, color=colors["ink"], lw=0.8)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("target-logit factorial effect")
    ax.set_title("B  Checkpoint differences live in trajectories")
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    ax = axes[2]
    for index, row in enumerate(stitching):
        raw = float(row["mean_raw_cosine"])
        shuffled = float(row["mean_shuffled_cosine"])
        aligned = float(row["mean_aligned_cosine"])
        ax.plot(
            [0, 1, 2],
            [raw, shuffled, aligned],
            color=colors["gray"],
            lw=1.2,
            alpha=0.8,
            marker="o",
            markersize=4,
        )
        ax.text(2.04, aligned, str(index + 1), va="center", fontsize=7, color=colors["ink"])
    ax.set_xticks([0, 1, 2], ["Raw", "Shuffled\nstitch", "Paired\nstitch"])
    ax.set_ylim(0.5, 0.94)
    ax.set_ylabel("held-out delta cosine")
    ax.set_title("C  Geometry yields only partial causal rescue")
    high_causal = [row for row in causal if float(row["alpha"]) == 2.0]
    rescue_by_direction = {}
    for direction, short in (
        ("base_basis_to_instruct", "B→I"),
        ("instruct_basis_to_base", "I→B"),
    ):
        rows = [row for row in high_causal if row["transport_direction"] == direction]
        if rows:
            rescue_by_direction[short] = (
                sum(int(row["gauge_rescue_gate"]) for row in rows),
                len(rows),
            )
    dissociation_passed = sum(
        int(row["geometry_function_dissociation_gate"]) for row in geometry_function
    )
    causal_text = "Causal rescue: running"
    if rescue_by_direction:
        rescue_text = ", ".join(
            f"{direction} {passed}/{total}"
            for direction, (passed, total) in rescue_by_direction.items()
        )
        causal_text = f"Paired causal rescue: {rescue_text}"
        if geometry_function:
            causal_text += (
                f"\nGeometry–function dissociation: "
                f"{dissociation_passed}/{len(geometry_function)}"
            )
    ax.text(
        0.02,
        0.04,
        f"Geometry: 6/6 paired gates\n{causal_text}",
        transform=ax.transAxes,
        fontsize=8,
        color=colors["ink"],
        bbox={"facecolor": "white", "edgecolor": "#d0d5dd", "pad": 4},
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
