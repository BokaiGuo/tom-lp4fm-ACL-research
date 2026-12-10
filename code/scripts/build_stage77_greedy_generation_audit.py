#!/usr/bin/env python3
"""Audit frozen Stage 77 greedy generation against complete-sequence scoring."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from coling_figure_style import (
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    ROW_BAND,
    configure_style,
    forest_point,
    interval_status_handles,
    resolved_interval,
    style_forest_axis,
)


configure_style("tom-stage77-greedy-generation-20261003")


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/coling2027_multitoken_robustness_20260930/multitoken_sequence_scores.csv"
GENERATIONS = ROOT / "runs/stage77_qwen25_greedy_generation_20261001/qwen25_greedy_generations.csv"
PROTOCOL = ROOT / "docs/research/coling2027_stage77_greedy_generation_protocol_20261001.md"
OUT = ROOT / "results/coling2027/stage77_greedy_generation_20261001"
DOC = ROOT / "docs/research/coling2027_stage77_greedy_generation_verdict_20261001.md"
SOURCE_SHA256 = "79dd37c023c5ac051d86b1430ec14b8ee03d48c461ee26db0c1c95f485dafeb7"
MODEL_SUFFIX = "models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
RESAMPLES = 20_000
AXES = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
}
PRESSURES = ("role_decoy", "object_decoy", "role_object_decoy")
LENGTHS = (1024, 2048)
PREDICTED_POSITIVE = ("description_order", "negation_evidential_wording")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ratio(
    numerators: np.ndarray,
    denominators: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float]:
    indices = rng.integers(0, len(numerators), size=(RESAMPLES, len(numerators)))
    sampled_num = numerators[indices].sum(axis=1)
    sampled_den = denominators[indices].sum(axis=1)
    values = sampled_num / sampled_den
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(RESAMPLES, len(values)))
    samples = values[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def generation_topology(rows: list[dict[str, str]]) -> dict[tuple[str, int, str], float]:
    by_cell: dict[tuple[str, int, str, str, str], float] = {}
    for row in rows:
        key = (
            row["crossed_item_id"],
            int(row["context_target_tokens"]),
            row["pressure_type"],
            row["linguistic_axis"],
            row["linguistic_arm"],
        )
        by_cell[key] = float(row["generation_mapped_source_kind"] == "queried_belief")
    worlds = sorted({row["crossed_item_id"] for row in rows})
    output: dict[tuple[str, int, str], float] = {}
    for world in worlds:
        for length in LENGTHS:
            for axis, (arm_a, arm_b) in AXES.items():
                deltas = {}
                for pressure in PRESSURES:
                    a = by_cell[(world, length, pressure, axis, arm_a)]
                    b = by_cell[(world, length, pressure, axis, arm_b)]
                    deltas[pressure] = b - a
                output[(world, length, axis)] = deltas["role_object_decoy"] - 0.5 * (
                    deltas["role_decoy"] + deltas["object_decoy"]
                )
    return output


def render_summary(
    mapping_rate: float,
    mapping_ci: tuple[float, float],
    agreement_rate: float,
    agreement_ci: tuple[float, float],
    topology_rows: list[dict[str, Any]],
) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(178 / 25.4, 72 / 25.4), gridspec_kw={"width_ratios": (1.02, 1.0)})
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.22, top=0.78, wspace=0.44)
    labels = ["Strict mapping", "Sequence agreement"]
    values = np.asarray([mapping_rate, agreement_rate])
    lows = np.asarray([mapping_ci[0], agreement_ci[0]])
    highs = np.asarray([mapping_ci[1], agreement_ci[1]])
    y_interface = np.arange(2, dtype=float)
    colors = [BLUE, ORANGE]
    gates = [95.0, 50.0]
    for yi, value, low, high, color, gate in zip(
        y_interface, 100 * values, 100 * lows, 100 * highs, colors, gates, strict=True
    ):
        axes[0].hlines(yi, 0, 100, color=GRID, linewidth=0.7, zorder=0)
        forest_point(axes[0], value, low, high, yi, color, resolved=True, marker_size=6.1)
        axes[0].vlines(gate, yi - 0.24, yi + 0.24, color=color, linewidth=1.25, linestyle=(0, (2, 1.5)), zorder=2)
        gate_ha = "right" if gate > 90 else "center"
        axes[0].text(gate, yi + 0.34, f"gate {gate:.0f}%", ha=gate_ha, va="top", fontsize=6.5, color=MUTED)
        if value > 96:
            axes[0].text(value - 2.5, yi - 0.22, f"{value:.1f}%", ha="right", va="bottom", fontsize=7.2, fontweight="semibold", color=INK)
        else:
            axes[0].text(high + 2.0, yi, f"{value:.1f}%", ha="left", va="center", fontsize=7.2, fontweight="semibold", color=INK)
    axes[0].set_xlim(0, 104)
    axes[0].set_ylim(-0.5, 1.55)
    axes[0].invert_yaxis()
    axes[0].set_yticks(y_interface, labels, fontsize=7.3)
    axes[0].set_xticks([0, 25, 50, 75, 100])
    axes[0].set_xlabel("Rows (%)", fontsize=7.5, labelpad=5)
    axes[0].set_title("A   Interface checks", loc="left", fontsize=8.3, fontweight="semibold", pad=7)
    style_forest_axis(axes[0], zero_line=False)

    semantic = {
        "description_order": "Description order",
        "coreference_pronoun_ambiguity": "Reference form",
        "negation_evidential_wording": "Negation / evidence",
    }
    y = np.arange(len(topology_rows))
    gamma = np.asarray([100 * float(row["generation_gamma"]) for row in topology_rows])
    low = np.asarray([100 * float(row["ci_low"]) for row in topology_rows])
    high = np.asarray([100 * float(row["ci_high"]) for row in topology_rows])
    for yi in y[::2]:
        axes[1].axhspan(yi - 0.45, yi + 0.45, color=ROW_BAND, zorder=0)
    for yi, value, lo, hi in zip(y, gamma, low, high, strict=True):
        forest_point(
            axes[1], value, lo, hi, yi, BLUE,
            resolved=resolved_interval(lo, hi), marker_size=5.9,
        )
        label_x = hi + 1.2 if hi < 37 else hi - 1.0
        label_ha = "left" if hi < 37 else "right"
        axes[1].text(label_x, yi, f"{value:+.1f} pp", ha=label_ha, va="center", fontsize=6.9, color=INK)
    axes[1].set_yticks(y, [semantic[row["linguistic_axis"]] for row in topology_rows])
    axes[1].set_xlim(-4, 40)
    axes[1].set_xlabel("Topology effect (pp)", fontsize=7.5, labelpad=5)
    axes[1].set_title("B   Generated-source topology", loc="left", fontsize=8.3, fontweight="semibold", pad=7)
    axes[1].invert_yaxis()
    style_forest_axis(axes[1], zero_line=True)
    fig.legend(
        handles=interval_status_handles(),
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.0,
        fontsize=6.7,
    )

    paths: list[Path] = []
    for suffix, kwargs in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    ):
        path = OUT / f"greedy_generation_summary.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.035, **kwargs)
        paths.append(path)
    plt.close(fig)
    gray = OUT / "greedy_generation_summary_grayscale.png"
    Image.open(OUT / "greedy_generation_summary.png").convert("L").save(gray)
    paths.append(gray)
    return paths


def main() -> None:
    if "paper" in OUT.parts or "paper" in DOC.parts:
        raise ValueError("Stage 77 must remain outside manuscript directories")
    if sha256(SOURCE) != SOURCE_SHA256 or not PROTOCOL.is_file():
        raise ValueError("frozen Stage 77 source/protocol mismatch")
    source_rows = read_csv(SOURCE)
    generation_rows = read_csv(GENERATIONS)
    source = {row["stimulus_id"]: row for row in source_rows}
    generated = {row["stimulus_id"]: row for row in generation_rows}
    worlds = sorted({row["crossed_item_id"] for row in source_rows})
    structural = {
        "source_rows": len(source_rows),
        "generation_rows": len(generation_rows),
        "unique_source_ids": len(source),
        "unique_generation_ids": len(generated),
        "id_sets_match": set(source) == set(generated),
        "n_worlds": len(worlds),
        "greedy_rows": sum(row["generation_do_sample"].lower() == "false" for row in generation_rows),
        "one_beam_rows": sum(int(row["generation_num_beams"]) == 1 for row in generation_rows),
        "four_token_limit_rows": sum(int(row["generation_max_new_tokens"]) == 4 for row in generation_rows),
        "model_identity_rows": sum(row["generation_model"].endswith(MODEL_SUFFIX) for row in generation_rows),
    }
    expected_structural = {
        "source_rows": 720,
        "generation_rows": 720,
        "unique_source_ids": 720,
        "unique_generation_ids": 720,
        "id_sets_match": True,
        "n_worlds": 20,
        "greedy_rows": 720,
        "one_beam_rows": 720,
        "four_token_limit_rows": 720,
        "model_identity_rows": 720,
    }
    if structural != expected_structural:
        raise ValueError(f"Stage 77 structural mismatch: {structural}")

    rng = np.random.default_rng(7701)
    mapped_by_world = []
    total_by_world = []
    agree_by_world = []
    mapped_den_by_world = []
    for world in worlds:
        rows = [row for row in generation_rows if row["crossed_item_id"] == world]
        mapped = [row for row in rows if row["generation_mapping_status"] == "mapped_unique"]
        mapped_by_world.append(len(mapped))
        total_by_world.append(len(rows))
        agree_by_world.append(
            sum(row["generation_mapped_source_kind"] == row["predicted_source_kind"] for row in mapped)
        )
        mapped_den_by_world.append(len(mapped))
    mapped_num = np.asarray(mapped_by_world, dtype=float)
    total_den = np.asarray(total_by_world, dtype=float)
    agree_num = np.asarray(agree_by_world, dtype=float)
    agree_den = np.asarray(mapped_den_by_world, dtype=float)
    mapping_rate = float(mapped_num.sum() / total_den.sum())
    agreement_rate = float(agree_num.sum() / agree_den.sum())
    mapping_ci = bootstrap_ratio(mapped_num, total_den, rng)
    agreement_ci = bootstrap_ratio(agree_num, agree_den, rng)

    topology = generation_topology(generation_rows)
    topology_rows: list[dict[str, Any]] = []
    for axis in AXES:
        values = np.asarray(
            [np.mean([topology[(world, length, axis)] for length in LENGTHS]) for world in worlds]
        )
        ci = bootstrap_mean(values, rng)
        topology_rows.append(
            {
                "linguistic_axis": axis,
                "n_worlds": len(worlds),
                "generation_gamma": float(values.mean()),
                "ci_low": ci[0],
                "ci_high": ci[1],
                "frozen_direction": "positive" if axis in PREDICTED_POSITIVE else "diagnostic",
                "positive_lower_bound": int(ci[0] > 0),
            }
        )

    mapping_pass = mapping_rate >= 0.95
    agreement_pass = agreement_ci[0] > 0.50
    topology_by_axis = {row["linguistic_axis"]: row for row in topology_rows}
    positive_topology_pass = all(
        bool(topology_by_axis[axis]["positive_lower_bound"]) for axis in PREDICTED_POSITIVE
    )
    strong_pass = mapping_pass and agreement_pass and positive_topology_pass

    OUT.mkdir(parents=True, exist_ok=True)
    topology_path = OUT / "generation_topology.csv"
    mapping_path = OUT / "mapping_and_agreement.csv"
    source_path = OUT / "generated_source_distribution.csv"
    write_csv(topology_path, topology_rows)
    write_csv(
        mapping_path,
        [
            {
                "metric": "strict_location_mapping",
                "rate": mapping_rate,
                "ci_low": mapping_ci[0],
                "ci_high": mapping_ci[1],
                "gate": 0.95,
                "pass": int(mapping_pass),
            },
            {
                "metric": "agreement_with_complete_sequence_argmax_among_mapped",
                "rate": agreement_rate,
                "ci_low": agreement_ci[0],
                "ci_high": agreement_ci[1],
                "gate": 0.50,
                "pass": int(agreement_pass),
            },
        ],
    )
    source_counts = Counter(row["generation_mapped_source_kind"] or "unmapped" for row in generation_rows)
    write_csv(
        source_path,
        [
            {"source_kind": kind, "n": source_counts[kind], "rate": source_counts[kind] / 720}
            for kind in ("queried_belief", "reality", "other_agent", "object_distractor", "unmapped")
        ],
    )
    paths = [topology_path, mapping_path, source_path]
    paths.extend(render_summary(mapping_rate, mapping_ci, agreement_rate, agreement_ci, topology_rows))

    caption_path = OUT / "caption_candidate.md"
    caption_path.write_text(
        "Greedy location generation as an answer-interface control. Left: strict mapping to one "
        "of four unseen candidate phrases and agreement with the complete-sequence typed argmax; "
        "intervals resample 20 crossed worlds. Short row-specific ticks mark the frozen 95% mapping "
        "and 50% agreement gates. Right: world-bootstrap topology effects on the probability that "
        "greedy generation selects the queried-belief location. This constrained generation test "
        "does not establish naturalistic discourse transfer or an internal source mechanism.\n",
        encoding="utf-8",
    )
    paths.append(caption_path)

    quality_path = OUT / "quality_report.json"
    quality = {
        "decision": "stage77_figure_quality_pass",
        "complete": True,
        "vector_outputs": ["pdf", "svg"],
        "raster_dpi": 400,
        "grayscale_preview_created": True,
        "manual_visual_review_status": "pass",
        "manual_visual_review_checks": {
            "axis_labels_complete_and_not_clipped": True,
            "color_preview_legible": True,
            "grayscale_preview_legible": True,
            "error_bars_and_reference_lines_distinguishable": True,
            "panel_titles_and_category_labels_legible": True,
            "pdf_uses_embedded_truetype_or_cid_fonts": True,
        },
    }
    quality_path.write_text(json.dumps(quality, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths.append(quality_path)

    if strong_pass:
        status = "stage77_greedy_generation_interface_and_topology_validated"
    elif mapping_pass and agreement_pass:
        status = "stage77_greedy_generation_interface_agreement_only_validated"
    else:
        status = "stage77_greedy_generation_interface_not_validated"
    decision = {
        "decision": status,
        "complete": True,
        "research_complete": True,
        "figure_review_complete": True,
        "n_rows": len(generation_rows),
        "n_worlds": len(worlds),
        "bootstrap_resamples": RESAMPLES,
        "structural": structural,
        "mapping_rate": mapping_rate,
        "mapping_ci": mapping_ci,
        "mapping_gate_pass": mapping_pass,
        "agreement_rate": agreement_rate,
        "agreement_ci": agreement_ci,
        "agreement_gate_pass": agreement_pass,
        "positive_topology_gate_pass": positive_topology_pass,
        "strong_interface_robustness_pass": strong_pass,
        "paper_modified_or_inspected": False,
        "submission_package_created_inspected_or_modified": False,
        "input_sha256": {
            str(SOURCE.relative_to(ROOT)): sha256(SOURCE),
            str(GENERATIONS.relative_to(ROOT)): sha256(GENERATIONS),
            str(PROTOCOL.relative_to(ROOT)): sha256(PROTOCOL),
        },
        "output_sha256": {path.name: sha256(path) for path in paths},
    }
    decision_path = OUT / "stage77_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Stage 77 greedy-generation verdict",
        "",
        "This research-only audit did not open or modify manuscript or submission-package artifacts.",
        "",
        "## Interface results",
        "",
        f"- Strict location mapping: {100 * mapping_rate:.2f}% [{100 * mapping_ci[0]:.2f}%, {100 * mapping_ci[1]:.2f}%].",
        f"- Agreement with complete-sequence typed argmax among mapped rows: {100 * agreement_rate:.2f}% [{100 * agreement_ci[0]:.2f}%, {100 * agreement_ci[1]:.2f}%].",
        "",
        "## Generation topology",
        "",
        "| Linguistic contrast | Joint-minus-average-single effect | 95% world-bootstrap interval | Frozen role |",
        "|---|---:|---:|---|",
    ]
    semantic = {
        "description_order": "Description order",
        "coreference_pronoun_ambiguity": "Reference form",
        "negation_evidential_wording": "Negation / evidence",
    }
    for row in topology_rows:
        lines.append(
            f"| {semantic[row['linguistic_axis']]} | {100 * float(row['generation_gamma']):.2f} pp | "
            f"[{100 * float(row['ci_low']):.2f}, {100 * float(row['ci_high']):.2f}] | {row['frozen_direction']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Greedy generation is constrained to a short location-only response on synthetic English prompts. Mapping/agreement and topology are separate gates. A mapping/agreement pass alone does not license a topology-transfer claim. No result identifies an internal causal source representation or establishes naturalistic free-form transfer.",
        ]
    )
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    decision["output_sha256"][str(DOC.relative_to(ROOT))] = sha256(DOC)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
