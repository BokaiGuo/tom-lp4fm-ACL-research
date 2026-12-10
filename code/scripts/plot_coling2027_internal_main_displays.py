#!/usr/bin/env python3
"""Render research-only main-display candidates from the numeric trace registry."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from coling_figure_style import (
    BLUE,
    DARK_TEAL,
    GRID,
    INK,
    MUTED,
    ORANGE,
    PURPLE,
    ROW_BAND,
    SKY,
    TEAL,
    configure_style,
    forest_point,
    interval_status_handles,
    resolved_interval,
    style_forest_axis,
)


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "results/coling2027/numeric_trace_registry_20261001/numeric_trace_registry.csv"
SPEC = ROOT / "results/coling2027/internal_rewrite_spec_20261001/rewrite_spec.json"
OUT = ROOT / "results/coling2027/internal_main_displays_20261001"

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export(fig: plt.Figure, stem: str) -> list[Path]:
    paths: list[Path] = []
    for suffix, kwargs in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    ):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.025, **kwargs)
        paths.append(path)
    return paths


def main() -> None:
    if "paper" in OUT.parts:
        raise ValueError("research-only figures must not write into a manuscript directory")
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    if not spec.get("complete") or spec.get("paper_modified") is not False:
        raise SystemExit("internal rewrite specification is not ready")
    trace_rows = read_csv(TRACE)
    traces = {row["trace_id"]: {**row, "values": json.loads(row["values_json"])} for row in trace_rows}
    required = {
        "T04", "T05", "T06", "T07", "T08", "T09", "T11", "T14", "T15", "T18",
        "T19", "T20", "T21", "T22", "T23", "T24", "T25",
    }
    if not required <= set(traces):
        raise ValueError(f"missing figure trace IDs: {sorted(required - set(traces))}")
    OUT.mkdir(parents=True, exist_ok=True)

    configure_style("tom-coling-main-displays-20261003")

    gap_specs = [
        ("T04", "Exact label balance", "Qwen2.5-7B Instruct", BLUE, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
        ("T05", "Exact label balance", "Llama-3.2-3B Instruct", ORANGE, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
        ("T06", "Query-aligned instruction", "Qwen2.5-7B Instruct", BLUE, "aligned_hidden_rate", "aligned_hidden_ci_low", "aligned_hidden_ci_high"),
        ("T07", "Query-aligned instruction", "Llama-3.2-3B Instruct", ORANGE, "aligned_hidden_rate", "aligned_hidden_ci_low", "aligned_hidden_ci_high"),
        ("T08", "Complete two-token sequence", "Qwen2.5-7B Instruct", BLUE, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
        ("T09", "Complete two-token sequence", "Llama-3.2-3B Instruct", ORANGE, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
        ("T14", "Complete two-token sequence", "DeepSeek-R1-Distill-Qwen-7B", PURPLE, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
        ("T19", "Complete two-token sequence", "Qwen2.5-3B Instruct", SKY, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
        ("T21", "Complete two-token sequence", "Mistral-7B v0.3 (vocab A)", TEAL, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
        ("T23", "Complete two-token sequence", "Mistral-7B v0.3 (vocab B)", DARK_TEAL, "hidden_rate", "hidden_ci_low", "hidden_ci_high"),
    ]
    gap_rows: list[dict[str, Any]] = []
    for trace_id, control, model, color, estimate_key, low_key, high_key in gap_specs:
        values = traces[trace_id]["values"]
        gap_rows.append(
            {
                "trace_id": trace_id,
                "control": control,
                "model": model,
                "hidden_wrong_source_rate": float(values[estimate_key]),
                "ci_low": float(values[low_key]),
                "ci_high": float(values[high_key]),
                "color": color,
            }
        )
    if not all(row["ci_low"] > 0 for row in gap_rows):
        raise ValueError("measurement display contains a non-positive lower bound")

    fig = plt.figure(figsize=(178 / 25.4, 96 / 25.4))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.62, 1.0), wspace=0.035)
    label_ax = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1], sharey=label_ax)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.18, top=0.92)
    y_positions = np.asarray([0, 1, 2.75, 3.75, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5], dtype=float)
    group_spans = ((-0.55, 1.55), (2.20, 4.30), (4.95, 11.05))
    for start, end in group_spans:
        label_ax.axhspan(start, end, color=ROW_BAND, zorder=0)
        ax.axhspan(start, end, color=ROW_BAND, zorder=0)
    for y, row in zip(y_positions, gap_rows, strict=True):
        value = row["hidden_wrong_source_rate"]
        low = row["ci_low"]
        high = row["ci_high"]
        forest_point(ax, value, low, high, y, row["color"], resolved=True, marker_size=5.8)
        text_x = min(high + 0.008, 0.365)
        text_ha = "left" if high + 0.008 <= 0.365 else "right"
        ax.text(text_x, y, f"{100 * value:.1f}%", va="center", ha=text_ha, fontsize=7.2, color=INK)
    ax.set_xlim(-0.005, 0.39)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Hidden wrong-source rate (%)", fontsize=7.8, labelpad=5)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([])
    style_forest_axis(ax, zero_line=True)

    label_ax.set_xlim(0, 1)
    label_ax.set_ylim(-0.75, 10.95)
    label_ax.invert_yaxis()
    label_ax.axis("off")
    label_ax.text(0.015, -0.88, "CONTROL", fontsize=6.5, color=MUTED, fontweight="semibold", va="bottom")
    label_ax.text(0.40, -0.88, "CHECKPOINT / PROFILE", fontsize=6.5, color=MUTED, fontweight="semibold", va="bottom")
    controls = (
        ("Exact label\nbalance", 0.5),
        ("Query-aligned\ninstruction", 3.25),
        ("Complete two-token\nsequence", 8.0),
    )
    for control, y in controls:
        label_ax.text(0.015, y, control, va="center", ha="left", fontsize=7.1, color=MUTED, fontweight="semibold", linespacing=1.12)
    for y, row in zip(y_positions, gap_rows, strict=True):
        label_ax.text(0.40, y, row["model"], va="center", ha="left", fontsize=7.25, color=INK)
    fig.text(
        0.625,
        0.945,
        "ESTIMATE (95% WORLD-BOOTSTRAP CI)",
        ha="left",
        va="top",
        fontsize=6.5,
        color=MUTED,
        fontweight="semibold",
    )
    gap_paths = export(fig, "measurement_gap_robustness")
    plt.close(fig)
    write_csv(OUT / "measurement_gap_robustness_data.csv", gap_rows)

    axis_specs = [
        ("description_order", "Description order", (-1.8, 10.0)),
        ("coreference_pronoun_ambiguity", "Reference form", (-1.8, 1.8)),
        ("negation_evidential_wording", "Negation / evidence", (-2.3, 4.2)),
    ]
    model_specs = [
        ("T18", "Qwen2.5-7B Instruct", BLUE),
        ("T20", "Qwen2.5-3B Instruct", SKY),
        ("T11", "Llama-3.2-3B Instruct", ORANGE),
        ("T15", "DeepSeek-R1-Distill-Qwen-7B", PURPLE),
        ("T22", "Mistral-7B v0.3 (vocab A)", TEAL),
        ("T24", "Mistral-7B v0.3 (vocab B)", DARK_TEAL),
    ]
    topology_rows: list[dict[str, Any]] = []
    for trace_id, model, color in model_specs:
        values = traces[trace_id]["values"]
        for axis_key, axis_label, _ in axis_specs:
            value = values[axis_key]
            topology_rows.append(
                {
                    "trace_id": trace_id,
                    "model": model,
                    "axis": axis_key,
                    "axis_label": axis_label,
                    "gamma": float(value["gamma"]),
                    "ci_low": float(value["ci_low"]),
                    "ci_high": float(value["ci_high"]),
                    "color": color,
                    "complete_sequence_interface": True,
                }
            )

    fig, axes = plt.subplots(1, 3, figsize=(178 / 25.4, 92 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.285, right=0.99, bottom=0.17, top=0.84, wspace=0.10)
    y = np.arange(len(model_specs), dtype=float)
    for ax, (axis_key, axis_label, xlim) in zip(axes, axis_specs, strict=True):
        rows = [row for row in topology_rows if row["axis"] == axis_key]
        for yi in y[::2]:
            ax.axhspan(yi - 0.48, yi + 0.48, color=ROW_BAND, zorder=0)
        for yi, row in zip(y, rows, strict=True):
            value = row["gamma"]
            forest_point(
                ax,
                value,
                row["ci_low"],
                row["ci_high"],
                yi,
                row["color"],
                resolved=resolved_interval(row["ci_low"], row["ci_high"]),
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, len(model_specs) - 0.45)
        ax.invert_yaxis()
        ax.set_title(axis_label, fontsize=8.2, fontweight="semibold", color=INK, pad=6)
        style_forest_axis(ax, zero_line=True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([model for _, model, _ in model_specs], fontsize=7.15)
    fig.supxlabel(r"Topology interaction $\Gamma$ (panel-specific scale)", fontsize=7.6, y=0.025)
    fig.legend(
        handles=interval_status_handles(),
        loc="upper center",
        bbox_to_anchor=(0.64, 0.985),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.15,
        fontsize=6.8,
    )
    topology_paths = export(fig, "complete_sequence_topology_boundary")
    plt.close(fig)
    write_csv(OUT / "complete_sequence_topology_boundary_data.csv", topology_rows)

    captions = [
        "# Internal display captions",
        "",
        "These are research-only caption candidates and contain no internal experiment IDs.",
        "",
        "## Measurement-gap robustness",
        "",
        "Binary-correct but typed-wrong responses remain positive after exact cyclic label balance, when both the instruction and query target the queried belief, and under complete equal-length two-token sequence scoring. Exact-balance and query-aligned estimates use 40 independent worlds per checkpoint; complete-sequence estimates use 20 independent worlds per checkpoint/profile. The complete-sequence result replicates in named Qwen, Llama, DeepSeek, and Mistral checkpoints. In Mistral it survives two wordpiece-disjoint vocabularies, although profile B exceeds profile A by 7.78 percentage points [2.22, 14.58]. Mistral supplies independent-architecture evidence, while DeepSeek uses a Qwen-family backbone. Intervals are bootstrap confidence intervals over worlds; named-checkpoint replication is not population-level model-family or arbitrary-vocabulary generality.",
        "",
        "## Complete-sequence topology boundary",
        "",
        "Linguistic topology is not invariant under the same complete two-token scoring interface. Each checkpoint/profile estimate uses 20 independent worlds, with Γ computed for the coded linguistic-axis comparison and intervals bootstrapped over worlds. Description order is positive in the two Qwen checkpoints and DeepSeek, unresolved in Llama and Mistral profile A, and positive in Mistral profile B. Reference form is unresolved throughout. Negation/evidential wording is positive only in Qwen2.5-7B, unresolved in Qwen2.5-3B and Llama, and negative in DeepSeek and both Mistral profiles. The within-Mistral description change blocks vocabulary-invariant topology wording.",
    ]
    caption_path = OUT / "caption_candidates.md"
    caption_path.write_text("\n".join(captions) + "\n", encoding="utf-8")

    all_paths = [
        *gap_paths,
        *topology_paths,
        OUT / "measurement_gap_robustness_data.csv",
        OUT / "complete_sequence_topology_boundary_data.csv",
        caption_path,
    ]
    decision = {
        "decision": "coling_internal_main_displays_validated",
        "complete": True,
        "research_only": True,
        "paper_modified": False,
        "submission_package_created_inspected_or_modified": False,
        "measurement_rows": len(gap_rows),
        "topology_rows": len(topology_rows),
        "measurement_all_ci_lower_bounds_positive": True,
        "topology_complete_sequence_interface_only": True,
        "deepseek_independent_architecture": False,
        "mistral_independent_architecture": True,
        "measurement_gap_has_independent_architecture_replication": True,
        "topology_invariant_across_named_checkpoints": False,
        "mistral_second_vocabulary_replication": True,
        "mistral_profile_b_minus_a_hidden_rate": float(traces["T25"]["values"]["profile_b_minus_a_hidden_rate"]),
        "mistral_gap_magnitude_vocabulary_sensitive": True,
        "input_sha256": {
            str(TRACE.relative_to(ROOT)): sha256(TRACE),
            str(SPEC.relative_to(ROOT)): sha256(SPEC),
        },
        "output_sha256": {path.name: sha256(path) for path in all_paths},
    }
    (OUT / "display_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
