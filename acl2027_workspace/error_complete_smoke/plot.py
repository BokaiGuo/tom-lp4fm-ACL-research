#!/usr/bin/env python3
"""Plot the real-data error-complete smoke-test outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    info = json.loads((run_dir / "final_info.json").read_text(encoding="utf-8"))
    with (run_dir / "intervention_rows.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    selected = [row for row in rows if row["component_set"] == "selected"]
    labels = ["Hidden failure" if row["outcome"] == "hidden_failure" else "Correct" for row in selected]
    before = np.asarray([float(row["baseline_belief_minus_competitor"]) for row in selected])
    after = np.asarray([float(row["intervention_belief_minus_competitor"]) for row in selected])
    x = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    for index in range(len(selected)):
        color = "#C44E52" if labels[index] == "Hidden failure" else "#4C72B0"
        ax.plot([x[index], x[index]], [before[index], after[index]], color=color, alpha=0.65)
        ax.scatter(x[index], before[index], facecolor="white", edgecolor=color, s=52, zorder=3)
        ax.scatter(x[index], after[index], color=color, s=52, zorder=3)
    ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Queried belief − comparison candidate log probability")
    ax.set_title("Selected-neuron ablation on held-out worlds\nopen = baseline, filled = ablated")
    fig.tight_layout()
    fig.savefig(run_dir / "Figure_1.png", dpi=220)
    fig.savefig(run_dir / "Figure_1.pdf")
    plt.close(fig)

    random_effects = np.asarray(
        [row["hidden_margin_delta_mean"] for row in info["random_controls"]]
    )
    selected_effect = float(info["selected_intervention"]["hidden_margin_delta_mean"])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(np.arange(len(random_effects)), random_effects, color="#8C8C8C", label="Matched random sets")
    ax.axhline(selected_effect, color="#C44E52", linewidth=2, label="Selected set")
    ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_xlabel("Random same-layer control")
    ax.set_ylabel("Mean hidden-failure margin change")
    ax.set_title("Exploratory causal effect versus matched controls")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(run_dir / "Figure_2.png", dpi=220)
    fig.savefig(run_dir / "Figure_2.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
