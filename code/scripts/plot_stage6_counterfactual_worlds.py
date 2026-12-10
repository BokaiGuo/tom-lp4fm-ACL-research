#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


WORLD_ORDER = ["L3-mis-reality", "L3-mis-other-agent", "L3-mis-object"]
PRESSURE_ORDER = ["object_decoy", "role_object_decoy"]
METRICS = [
    ("policy_capture_gain", "Policy Capture Gain", "viridis", "{:.2f}"),
    ("semantic_retention_loss", "Semantic Retention Loss", "magma", "{:.2f}"),
    ("off_policy_leak_rate", "Off-Policy Leak", "cividis", "{:.2f}"),
    ("behavioral_world_gate_passed", "Behavioral Gate", "Greens", "{:.0f}"),
]


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _ordered_rows(rows: list[dict[str, str]]) -> tuple[list[str], list[int], dict[tuple[str, int], dict[str, str]]]:
    lengths = sorted({int(row["context_target_tokens"]) for row in rows})
    labels: list[str] = []
    lookup: dict[tuple[str, int], dict[str, str]] = {}
    for pressure in PRESSURE_ORDER:
        for world in WORLD_ORDER:
            label = f"{pressure}\n{world.replace('L3-mis-', 'mis-')}"
            labels.append(label)
            for row in rows:
                if row["pressure_type"] == pressure and row["counterfactual_world"] == world:
                    lookup[(label, int(row["context_target_tokens"]))] = row
    return labels, lengths, lookup


def _plot(rows: list[dict[str, str]], output: Path) -> None:
    import matplotlib.pyplot as plt

    labels, lengths, lookup = _ordered_rows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), constrained_layout=True)
    for ax, (metric, title, cmap, fmt) in zip(axes.flat, METRICS):
        matrix: list[list[float]] = []
        for label in labels:
            matrix.append([_float(lookup[(label, length)], metric) for length in lengths])
        image = ax.imshow(matrix, aspect="auto", cmap=cmap)
        flat_values = [value for row_values in matrix for value in row_values]
        min_value = min(flat_values)
        max_value = max(flat_values)
        cmap_obj = plt.get_cmap(cmap)
        ax.set_title(title)
        ax.set_xticks(range(len(lengths)))
        ax.set_xticklabels([str(length) for length in lengths])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("context target tokens")
        for y, row_values in enumerate(matrix):
            for x, value in enumerate(row_values):
                if max_value == min_value:
                    norm = 0.5
                else:
                    norm = (value - min_value) / (max_value - min_value)
                red, green, blue, _ = cmap_obj(norm)
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                color = "black" if luminance > 0.58 else "white"
                ax.text(x, y, fmt.format(value), ha="center", va="center", color=color, fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Stage-6 counterfactual pressure-world arbitration.")
    parser.add_argument(
        "--summary",
        default="results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/counterfactual_world_summary.csv",
    )
    parser.add_argument(
        "--output",
        default="results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/figure_stage6_counterfactual_worlds.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _read_csv(args.summary)
    _plot(rows, Path(args.output))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
