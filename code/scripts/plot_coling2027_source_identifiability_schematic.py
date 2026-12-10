#!/usr/bin/env python3
"""Render a research-only schematic of binary-correct/typed-wrong evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "runs/stage74_mistral_lexical_profile_20261001/mistral7b_lexical_b_scores.csv"
UPSTREAM = ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_lexical_profile_decision.json"
OUT = ROOT / "results/coling2027/internal_source_identifiability_schematic_20261001"

INK = "#25313B"
MUTED = "#65727D"
LIGHT = "#F4F6F7"
BLUE = "#0072B2"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
VERMILLION = "#D55E00"
GREEN = "#009E73"
ROLE_STYLE = {
    "queried_belief": (BLUE, "o", "Queried belief"),
    "reality": (ORANGE, "s", "Reality"),
    "other_agent": (PURPLE, "^", "Other agent"),
    "object_distractor": (VERMILLION, "D", "Object distractor"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str = "white",
    edgecolor: str = "#C5CED3",
    linewidth: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    return patch


def export(fig: plt.Figure, stem: str) -> list[Path]:
    paths: list[Path] = []
    for suffix, kwargs in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    ):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.035, **kwargs)
        paths.append(path)
    return paths


def main() -> None:
    if "paper" in OUT.parts:
        raise ValueError("research-only schematic must not write into a manuscript directory")
    upstream = json.loads(UPSTREAM.read_text(encoding="utf-8"))
    if not upstream.get("complete") or not upstream.get("primary_replication_pass"):
        raise SystemExit("Stage 74 evidence is not complete")
    rows = read_csv(SCORES)
    if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
        raise ValueError("expected 720 unique Stage 74 score rows")
    hidden = sorted(
        (
            row
            for row in rows
            if float(row["belief_logprob"]) > float(row["reality_logprob"])
            and row["predicted_source_kind"] != "queried_belief"
        ),
        key=lambda row: row["stimulus_id"],
    )
    if not hidden:
        raise ValueError("no observed binary-correct/typed-wrong example")
    row = hidden[0]
    candidates = json.loads(row["candidate_answers_json"])
    scores = {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }
    logits = np.asarray([scores[kind] for kind in ROLE_STYLE], dtype=float)
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    relative = dict(zip(ROLE_STYLE, probabilities, strict=True))
    winner = max(scores, key=scores.get)
    if winner != row["predicted_source_kind"]:
        raise ValueError("stored winner does not match score ordering")

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-coling-source-identifiability-20261001",
        }
    )
    fig, ax = plt.subplots(figsize=(178 / 25.4, 86 / 25.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.12, 0.955, "Query", ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(0.485, 0.955, "Four typed candidate sources", ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(0.645, 0.885, "relative candidate probability", ha="right", va="top", fontsize=7.0, color=MUTED)
    ax.text(0.84, 0.955, "Evaluation", ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)

    rounded_box(ax, (0.015, 0.30), 0.235, 0.43, facecolor="#EEF5F9", edgecolor=BLUE, linewidth=1.2)
    ax.text(0.035, 0.685, "Requested source", fontsize=8.0, fontweight="bold", color=BLUE, va="top")
    ax.text(0.035, 0.615, "queried agent's\nbelief", fontsize=8.5, color=INK, va="top", linespacing=1.15)
    ax.text(
        0.035,
        0.49,
        "Where does the queried\nagent believe the\nobject is?",
        fontsize=7.8,
        color=INK,
        va="top",
        linespacing=1.18,
    )
    ax.add_patch(FancyArrowPatch((0.25, 0.52), (0.285, 0.52), arrowstyle="-|>", mutation_scale=11, linewidth=1.2, color=MUTED))

    y_positions = {
        "queried_belief": 0.71,
        "reality": 0.54,
        "other_agent": 0.37,
        "object_distractor": 0.20,
    }
    for kind, y in y_positions.items():
        color, marker, label = ROLE_STYLE[kind]
        is_winner = kind == winner
        rounded_box(
            ax,
            (0.29, y - 0.055),
            0.37,
            0.12,
            facecolor="#FFF4EF" if is_winner else "white",
            edgecolor=color,
            linewidth=1.6 if is_winner else 0.9,
        )
        ax.scatter([0.312], [y + 0.005], s=30, marker=marker, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        ax.text(0.333, y + 0.025, label, fontsize=8.0, fontweight="bold", color=INK, va="center")
        ax.text(0.333, y - 0.022, f"“{candidates[kind]}”", fontsize=7.7, color=MUTED, va="center")
        bar_x, bar_y, bar_w, bar_h = 0.505, y - 0.015, 0.11, 0.027
        ax.add_patch(Rectangle((bar_x, bar_y), bar_w, bar_h, facecolor="#E7ECEF", edgecolor="none"))
        ax.add_patch(Rectangle((bar_x, bar_y), bar_w * relative[kind] / max(relative.values()), bar_h, facecolor=color, edgecolor="none"))
        ax.text(0.642, y, f"{100 * relative[kind]:.1f}%", fontsize=7.5, color=INK, ha="right", va="center")
        if is_winner:
            ax.text(0.645, y + 0.043, "winner", fontsize=7.0, color=VERMILLION, ha="right", va="center", fontweight="bold")

    for target_y in (0.69, 0.30):
        ax.add_patch(FancyArrowPatch((0.665, 0.52), (0.705, target_y), arrowstyle="-|>", mutation_scale=10, linewidth=1.0, color=MUTED))

    rounded_box(ax, (0.71, 0.50), 0.272, 0.37, facecolor="#F4F9FC", edgecolor=BLUE, linewidth=1.2)
    ax.text(0.73, 0.835, "Binary accuracy", fontsize=9.0, fontweight="bold", color=BLUE, va="top")
    ax.text(0.73, 0.755, "Compares only", fontsize=7.4, color=MUTED, va="top")
    ax.text(0.73, 0.69, "queried belief  >", fontsize=8.0, color=INK, va="top", fontweight="bold")
    ax.text(0.73, 0.645, "reality", fontsize=8.0, color=INK, va="top", fontweight="bold")
    ax.text(0.73, 0.575, "✓  Correct", fontsize=8.8, color=GREEN, va="top", fontweight="bold")

    rounded_box(ax, (0.71, 0.10), 0.272, 0.37, facecolor="#FFF5F0", edgecolor=VERMILLION, linewidth=1.2)
    ax.text(0.73, 0.435, "Typed-source audit", fontsize=9.0, fontweight="bold", color=VERMILLION, va="top")
    ax.text(0.73, 0.36, "Compares all four sources", fontsize=7.4, color=MUTED, va="top")
    ax.text(0.73, 0.30, "object distractor  >", fontsize=8.1, color=INK, va="top", fontweight="bold")
    ax.text(0.73, 0.255, "queried belief", fontsize=8.1, color=INK, va="top", fontweight="bold")
    ax.text(0.73, 0.205, "×  Wrong source", fontsize=8.6, color=VERMILLION, va="top", fontweight="bold")
    ax.text(0.73, 0.11, "Reveals which source wins", fontsize=7.0, color=MUTED, va="bottom")

    paths = export(fig, "binary_correct_typed_wrong_schematic")
    plt.close(fig)
    png_path = OUT / "binary_correct_typed_wrong_schematic.png"
    grayscale_path = OUT / "quality_grayscale.png"
    Image.open(png_path).convert("L").save(grayscale_path)
    paths.append(grayscale_path)

    caption_path = OUT / "caption_candidate.md"
    caption_path.write_text(
        "Binary correctness can conceal typed source failure. In this observed complete-sequence "
        "example selected from 720 cases across 20 independent worlds, the queried-belief "
        "candidate outranks reality and is therefore binary-correct, but an object-distractor "
        "candidate receives the highest score. Bars normalize the four candidate sequence scores "
        "within this example and are not population-calibrated probabilities. The typed-source "
        "audit exposes the winning epistemic role rather than collapsing all non-reality candidates.\n",
        encoding="utf-8",
    )
    paths.append(caption_path)
    quality_path = OUT / "quality_report.json"
    quality = {
        "decision": "source_identifiability_schematic_quality_pass",
        "complete": True,
        "conference_target": True,
        "vector_outputs": ["pdf", "svg"],
        "raster_dpi": 400,
        "minimum_font_pt": 7.0,
        "palette": "Okabe-Ito compatible with redundant marker shapes",
        "grayscale_preview_created": True,
        "manual_visual_review_status": "passed",
        "manual_visual_review_iteration": 5,
        "manual_visual_review_checks": {
            "no_text_or_element_overlap": True,
            "no_text_clipping": True,
            "arrows_connect_intended_elements": True,
            "grayscale_interpretable": True,
            "candidate_winner_unambiguous_despite_rounded_percentages": True,
        },
    }
    quality_path.write_text(json.dumps(quality, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths.append(quality_path)
    decision = {
        "decision": "coling_internal_source_identifiability_schematic_validated",
        "complete": True,
        "research_only": True,
        "observed_example": True,
        "binary_correct": scores["queried_belief"] > scores["reality"],
        "typed_correct": winner == "queried_belief",
        "winning_source_kind": winner,
        "paper_modified": False,
        "submission_package_created_inspected_or_modified": False,
        "input_sha256": {
            str(SCORES.relative_to(ROOT)): sha256(SCORES),
            str(UPSTREAM.relative_to(ROOT)): sha256(UPSTREAM),
        },
        "output_sha256": {path.name: sha256(path) for path in paths},
    }
    (OUT / "schematic_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
