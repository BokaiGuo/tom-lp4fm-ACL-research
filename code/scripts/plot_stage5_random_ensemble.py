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


def _plot(alpha_rows: list[dict[str, str]], output: Path) -> None:
    import matplotlib.pyplot as plt

    alpha_rows = sorted(alpha_rows, key=lambda row: _float(row, "alpha"))
    alphas = [_float(row, "alpha") for row in alpha_rows]
    belief_abs = [_float(row, "belief_mean_abs_steering") for row in alpha_rows]
    random_p95 = [_float(row, "random_abs_p95") for row in alpha_rows]
    source = [_float(row, "source_delta_binding") for row in alpha_rows]
    target = [_float(row, "target_delta_binding") for row in alpha_rows]
    argmax = [_float(row, "mean_argmax_change") for row in alpha_rows]
    erase = [_float(row, "erase_belief_delta_binding") for row in alpha_rows]
    random_erase = [_float(row, "random_erase_abs_p95") for row in alpha_rows]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), constrained_layout=True)
    ax = axes[0][0]
    ax.plot(alphas, belief_abs, marker="o", label="belief direction")
    ax.plot(alphas, random_p95, marker="o", label="random p95")
    ax.set_title("Calibration Against Random Directions")
    ax.set_xlabel("alpha")
    ax.set_ylabel("mean |delta binding margin|")
    ax.legend(frameon=False)

    ax = axes[0][1]
    ax.axhline(0, color="0.2", linewidth=0.8)
    ax.plot(alphas, source, marker="o", label="source steering")
    ax.plot(alphas, target, marker="o", label="target steering")
    ax.set_title("Typed Direction Sign")
    ax.set_xlabel("alpha")
    ax.set_ylabel("delta binding margin")
    ax.legend(frameon=False)

    ax = axes[1][0]
    ax.plot(alphas, argmax, marker="o", color="#7a3b00")
    ax.axhline(0.05, color="0.4", linestyle="--", linewidth=0.8)
    ax.set_title("Typed Argmax Change")
    ax.set_xlabel("alpha")
    ax.set_ylabel("mean argmax-change rate")

    ax = axes[1][1]
    ax.plot(alphas, [abs(value) for value in erase], marker="o", label="belief erasure")
    ax.plot(alphas, random_erase, marker="o", label="random erasure p95")
    ax.axhline(0.05, color="0.4", linestyle="--", linewidth=0.8)
    ax.set_title("Erasure Calibration")
    ax.set_xlabel("alpha")
    ax.set_ylabel("|delta binding margin|")
    ax.legend(frameon=False)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="0.9", linewidth=0.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Stage-5 random ensemble calibration.")
    parser.add_argument(
        "--alpha-summary",
        default=(
            "results/oral_readiness_pack_20260707/stage5_final_token_random_ensemble_alpha_sweep/"
            "stage5_random_ensemble_alpha_summary.csv"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "results/oral_readiness_pack_20260707/stage5_final_token_random_ensemble_alpha_sweep/"
            "figure_stage5_final_token_calibration.png"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _read_csv(args.alpha_summary)
    _plot(rows, Path(args.output))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
