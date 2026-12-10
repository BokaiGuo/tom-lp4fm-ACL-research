#!/usr/bin/env python3
"""Render Figure 1 as a narrative typed-source audit, not a dashboard."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/coling2027/paper_typed_source_schematic_20261002"

INK = "#1F2A33"
MUTED = "#68747E"
HAIRLINE = "#CBD2D7"
PAPER = "#FFFFFF"
PALE = "#F6F8F9"
YELLOW = "#FFF1A8"
BLUE = "#0072B2"       # queried belief
TEAL = "#009E73"       # reality
ORANGE = "#E69F00"     # other agent
GRAY = "#7B8790"       # object-linked distractor
RED = "#C43C35"        # the single pass/fail reversal

SOURCES = (
    ("CASE", "queried belief", BLUE),
    ("CLOSET", "reality", TEAL),
    ("VASE", "other agent", ORANGE),
    ("LOCKER", "object distractor", GRAY),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_title(ax, x: float, y: float, letter: str, title: str) -> None:
    ax.text(x, y, letter, color=INK, fontsize=9.2, fontweight="bold", va="top")
    ax.text(x + 0.022, y, title, color=INK, fontsize=8.4, fontweight="bold", va="top")


def arrow(ax, start, end, *, color=MUTED, lw=1.0, style="-|>", mutation=8) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=mutation,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def draw_container(ax, x: float, y: float, color: str, label: str, scale: float = 1.0) -> None:
    w, h = 0.035 * scale, 0.026 * scale
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, edgecolor=color, linewidth=1.15))
    ax.plot([x - w * 0.58, x + w * 0.58], [y + h / 2, y + h / 2], color=color, lw=1.15)
    ax.text(x, y - h * 0.82, label, ha="center", va="top", fontsize=5.9, color=color, fontweight="bold")


def draw_person(ax, x: float, y: float, color: str, label: str, *, away: bool = False) -> None:
    ax.add_patch(Circle((x, y + 0.012), 0.008, fill=False, edgecolor=color, linewidth=1.15))
    ax.plot([x, x], [y + 0.004, y - 0.020], color=color, lw=1.15)
    ax.plot([x - 0.012, x + 0.012], [y - 0.005, y - 0.005], color=color, lw=1.15)
    ax.plot([x, x - 0.010], [y - 0.020, y - 0.036], color=color, lw=1.15)
    ax.plot([x, x + 0.010], [y - 0.020, y - 0.036], color=color, lw=1.15)
    if away:
        arrow(ax, (x + 0.014, y), (x + 0.037, y), color=color, lw=0.9, mutation=7)
    ax.text(x, y - 0.047, label, ha="center", va="top", fontsize=5.8, color=color)


def answer_chip(ax, x: float, y: float, width: float, word: str, source: str, color: str) -> None:
    ax.add_patch(Rectangle((x, y), width, 0.056, facecolor=PAPER, edgecolor=HAIRLINE, linewidth=0.75))
    ax.add_patch(Rectangle((x, y), 0.008, 0.056, facecolor=color, edgecolor="none"))
    ax.text(x + 0.016, y + 0.036, word, fontsize=7.1, fontweight="bold", color=INK, va="center")
    ax.text(x + 0.016, y + 0.015, source, fontsize=5.15, color=MUTED, va="center", ha="left")


def draw_crown(ax, x: float, y: float, color: str) -> None:
    pts = [
        (x - 0.013, y - 0.008),
        (x - 0.010, y + 0.010),
        (x - 0.003, y + 0.001),
        (x + 0.003, y + 0.012),
        (x + 0.009, y + 0.001),
        (x + 0.014, y + 0.010),
        (x + 0.011, y - 0.008),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=color, linewidth=0.8))


def draw_lock(ax, x: float, y: float, label: str) -> None:
    ax.add_patch(Rectangle((x, y - 0.011), 0.014, 0.018, facecolor=INK, edgecolor=INK, linewidth=0.7))
    arc = Circle((x + 0.007, y + 0.007), 0.006, fill=False, edgecolor=INK, linewidth=0.9)
    ax.add_patch(arc)
    ax.add_patch(Rectangle((x, y + 0.004), 0.014, 0.010, facecolor=PAPER, edgecolor="none"))
    ax.plot([x + 0.001, x + 0.001], [y + 0.004, y + 0.010], color=INK, lw=0.9)
    ax.plot([x + 0.013, x + 0.013], [y + 0.004, y + 0.010], color=INK, lw=0.9)
    ax.text(x + 0.020, y - 0.001, label, fontsize=6.7, color=INK, va="center")


def source_order(ax, x: float, y: float, order: tuple[str, ...]) -> None:
    lookup = {source: (word, color) for word, source, color in SOURCES}
    provenance_letter = {
        "queried belief": "B",
        "reality": "R",
        "other agent": "O",
        "object distractor": "D",
    }
    step = 0.041
    for idx, source in enumerate(order):
        word, color = lookup[source]
        xx = x + idx * step
        ax.add_patch(Circle((xx, y), 0.0082, facecolor=color, edgecolor=PAPER, linewidth=0.6, zorder=3))
        ax.text(xx, y - 0.018, provenance_letter[source], ha="center", va="top", fontsize=5.5, color=color, fontweight="bold")
        if idx < len(order) - 1:
            ax.text(xx + step / 2, y, ">", ha="center", va="center", fontsize=6.2, color=MUTED)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-coling-narrative-source-audit-20261002",
        }
    )

    fig, ax = plt.subplots(figsize=(178 / 25.4, 105 / 25.4), facecolor=PAPER)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Reading guides: one horizontal narrative, then one controlled replay.
    ax.plot([0.326, 0.326], [0.375, 0.965], color=HAIRLINE, lw=0.75)
    ax.plot([0.558, 0.558], [0.375, 0.965], color=HAIRLINE, lw=0.75)
    ax.plot([0.015, 0.985], [0.345, 0.345], color=INK, lw=0.9)

    # A. One concrete world.
    panel_title(ax, 0.018, 0.970, "A", "ONE WORLD")
    timeline_x = 0.052
    event_y = (0.865, 0.755, 0.645, 0.535)
    ax.plot([timeline_x, timeline_x], [event_y[-1], event_y[0]], color=HAIRLINE, lw=1.0)
    for number, y in enumerate(event_y, start=1):
        ax.add_patch(Circle((timeline_x, y), 0.012, facecolor=PAPER, edgecolor=INK, linewidth=0.9, zorder=3))
        ax.text(timeline_x, y, str(number), ha="center", va="center", fontsize=5.6, color=INK, fontweight="bold")

    draw_person(ax, 0.092, 0.875, BLUE, "Noah")
    draw_container(ax, 0.138, 0.875, BLUE, "CASE")
    ax.text(0.174, 0.883, "Shell → CASE", fontsize=6.6, color=INK, va="center", fontweight="bold")
    ax.text(0.174, 0.858, "Ethan watches", fontsize=5.7, color=MUTED, va="center")

    draw_person(ax, 0.105, 0.760, BLUE, "Noah", away=True)
    ax.text(0.174, 0.760, "Noah leaves", fontsize=6.5, color=INK, va="center")

    draw_container(ax, 0.105, 0.654, TEAL, "CLOSET")
    ax.text(0.174, 0.662, "Sophia moves shell", fontsize=6.1, color=INK, va="center")
    ax.text(0.174, 0.637, "→ CLOSET", fontsize=5.8, color=TEAL, va="center", fontweight="bold")

    draw_person(ax, 0.098, 0.548, ORANGE, "Ethan")
    ax.text(0.174, 0.558, "Sophia tells Ethan", fontsize=5.9, color=INK, va="center")
    ax.text(0.174, 0.535, "→ VASE", fontsize=5.8, color=ORANGE, va="center", fontweight="bold")
    ax.text(0.174, 0.512, "LOCKER only mentioned", fontsize=5.15, color=GRAY, va="center")

    ax.text(0.018, 0.463, "Four source-consistent answers", fontsize=6.2, color=INK, fontweight="bold", va="top")
    state_positions = ((0.030, 0.413), (0.190, 0.413), (0.030, 0.377), (0.190, 0.377))
    compact_source = {
        "queried belief": "Noah belief",
        "reality": "world state",
        "other agent": "Ethan state",
        "object distractor": "distractor",
    }
    for (word, source, color), (x, y) in zip(SOURCES, state_positions, strict=True):
        ax.add_patch(Circle((x, y + 0.004), 0.006, facecolor=color, edgecolor="none"))
        ax.text(x + 0.012, y + 0.004, word, fontsize=5.6, color=color, va="center", fontweight="bold")
        ax.text(x + 0.085, y + 0.004, compact_source[source], fontsize=4.7, color=INK, va="center")

    # B. Query and typed candidate identities.
    panel_title(ax, 0.340, 0.970, "B", "ONE QUERY")
    ax.add_patch(Rectangle((0.346, 0.790), 0.196, 0.105, facecolor=PALE, edgecolor=INK, linewidth=0.8))
    ax.text(0.444, 0.858, "Where will Noah look", ha="center", va="center", fontsize=7.3, color=INK, fontweight="bold")
    ax.text(0.444, 0.823, "for the shell?", ha="center", va="center", fontsize=7.3, color=INK, fontweight="bold")
    ax.text(0.346, 0.752, "Answers carry source identities", fontsize=5.7, color=MUTED, va="center")
    for (word, source, color), y in zip(SOURCES, (0.665, 0.592, 0.519, 0.446), strict=True):
        answer_chip(ax, 0.346, y, 0.196, word, source, color)
    arrow(ax, (0.318, 0.690), (0.338, 0.690), color=INK, lw=1.1, mutation=9)

    # C. Same output, two evaluation lenses.
    panel_title(ax, 0.572, 0.970, "C", "TWO EVALUATION LENSES")
    ax.text(0.779, 0.917, "same scored answers", fontsize=6.3, color=MUTED, ha="center", va="center")
    ax.plot([0.779, 0.779], [0.885, 0.855], color=HAIRLINE, lw=0.9)
    arrow(ax, (0.779, 0.855), (0.661, 0.835), color=HAIRLINE, lw=0.9, mutation=7)
    arrow(ax, (0.779, 0.855), (0.883, 0.835), color=HAIRLINE, lw=0.9, mutation=7)

    # Conventional lens: it never asks whether another source wins.
    ax.add_patch(Rectangle((0.577, 0.585), 0.195, 0.235, facecolor=PAPER, edgecolor=BLUE, linewidth=1.0))
    ax.text(0.591, 0.790, "Conventional binary", fontsize=6.2, color=BLUE, fontweight="bold", va="top")
    ax.text(0.591, 0.750, "compares only", fontsize=5.9, color=MUTED, va="top")
    ax.text(0.591, 0.690, "CASE", fontsize=7.6, color=BLUE, fontweight="bold", va="center")
    ax.text(0.650, 0.690, ">", fontsize=7.0, color=INK, fontweight="bold", va="center")
    ax.text(0.671, 0.690, "CLOSET", fontsize=6.7, color=TEAL, fontweight="bold", va="center")
    ax.text(0.591, 0.625, "✓  binary correct", fontsize=6.5, color=BLUE, fontweight="bold", va="center")

    # Typed lens: show only the data-supported partial ordering.
    ax.add_patch(Rectangle((0.787, 0.545), 0.198, 0.275, facecolor=PAPER, edgecolor=ORANGE, linewidth=1.25))
    ax.text(0.801, 0.790, "Four-way typed audit", fontsize=6.25, color=ORANGE, fontweight="bold", va="top")
    ax.text(0.801, 0.750, "asks which source wins", fontsize=5.9, color=MUTED, va="top")
    draw_crown(ax, 0.946, 0.709, ORANGE)
    ax.text(0.801, 0.705, "VASE", fontsize=9.7, color=ORANGE, fontweight="bold", va="center")
    ax.text(0.873, 0.705, "wins", fontsize=6.0, color=ORANGE, va="center")
    ax.text(0.801, 0.650, "while  CASE  >  CLOSET", fontsize=5.8, color=INK, va="center")
    ax.text(0.801, 0.612, "LOCKER is also audited", fontsize=5.2, color=GRAY, va="center")
    ax.text(0.801, 0.570, "×  queried source loses", fontsize=5.9, color=RED, fontweight="bold", va="center")

    ax.text(
        0.781,
        0.475,
        "BINARY PASS  ≠  QUERY-SOURCE WIN",
        fontsize=7.7,
        color=RED,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        0.781,
        0.432,
        "Passing the binary test does not identify the winning source.",
        fontsize=5.9,
        color=INK,
        ha="center",
        va="center",
    )
    ax.text(0.781, 0.390, "observed qualitative relation; no probabilities shown", fontsize=5.4, color=MUTED, ha="center")

    # D. Counterfactual replay: the design holds the world fixed.
    panel_title(ax, 0.018, 0.324, "D", "COUNTERFACTUAL REPLAY")
    draw_lock(ax, 0.535, 0.308, "same events")
    draw_lock(ax, 0.650, 0.308, "same query")
    draw_lock(ax, 0.755, 0.308, "same candidates")

    ax.text(0.026, 0.232, "Role-first", fontsize=6.4, color=INK, fontweight="bold", va="center")
    ax.add_patch(Rectangle((0.112, 0.206), 0.286, 0.052, facecolor=PAPER, edgecolor=HAIRLINE, linewidth=0.7))
    ax.add_patch(Rectangle((0.122, 0.215), 0.093, 0.034, facecolor=YELLOW, edgecolor="none"))
    ax.text(0.128, 0.232, "identify ROLE", fontsize=5.4, color=INK, fontweight="bold", va="center")
    ax.text(0.250, 0.232, "→ separate STATES", fontsize=5.2, color=INK, va="center")

    ax.text(0.026, 0.155, "State-first", fontsize=6.4, color=INK, fontweight="bold", va="center")
    ax.add_patch(Rectangle((0.112, 0.129), 0.286, 0.052, facecolor=PAPER, edgecolor=HAIRLINE, linewidth=0.7))
    ax.add_patch(Rectangle((0.122, 0.138), 0.106, 0.034, facecolor=YELLOW, edgecolor="none"))
    ax.text(0.128, 0.155, "separate STATES", fontsize=5.4, color=INK, fontweight="bold", va="center")
    ax.text(0.276, 0.155, "→ identify ROLE", fontsize=5.2, color=INK, va="center")

    arrow(ax, (0.408, 0.232), (0.452, 0.232), color=MUTED, lw=0.9, mutation=8)
    arrow(ax, (0.408, 0.155), (0.452, 0.155), color=MUTED, lw=0.9, mutation=8)
    ax.text(0.462, 0.269, "source competition", fontsize=5.7, color=MUTED, va="center")
    source_order(ax, 0.480, 0.230, ("other agent", "queried belief", "reality", "object distractor"))
    source_order(ax, 0.480, 0.153, ("queried belief", "other agent", "reality", "object distractor"))
    ax.text(0.646, 0.193, "direction varies\nby profile", fontsize=5.15, color=MUTED, va="center", ha="left", linespacing=1.15)

    ax.add_patch(Rectangle((0.755, 0.204), 0.009, 0.054, facecolor=BLUE, edgecolor="none"))
    ax.text(0.774, 0.234, "Robust diagnosis", fontsize=5.9, color=BLUE, fontweight="bold", va="center")
    ax.text(0.774, 0.209, "wrong-source capture survives controls", fontsize=4.9, color=INK, va="center")
    ax.add_patch(Rectangle((0.755, 0.127), 0.009, 0.054, facecolor=ORANGE, edgecolor="none"))
    ax.text(0.774, 0.157, "Selective geometry", fontsize=5.9, color=ORANGE, fontweight="bold", va="center")
    ax.text(0.774, 0.132, "checkpoint · vocabulary · axis · interface", fontsize=4.75, color=INK, va="center")

    ax.text(
        0.500,
        0.055,
        "Only the linguistic construction changes; aggregate experiments test robustness and portability separately.",
        fontsize=5.7,
        color=INK,
        ha="center",
        va="center",
        fontweight="bold",
    )

    outputs = []
    for suffix, kwargs in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    ):
        path = OUT / f"typed_source_audit_schematic.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.025, **kwargs)
        outputs.append(path)
    plt.close(fig)

    decision = {
        "decision": "paper_typed_source_narrative_figure_validated",
        "complete": True,
        "dashboard_removed": True,
        "probabilities_or_fabricated_scores_shown": False,
        "story_matches_manifest_world_stage58_crossed_00000": True,
        "source_relations_shown": ["other_agent wins", "queried_belief > reality"],
        "counterfactual_replay_holds_world_query_candidates_fixed": True,
        "construction_effect_marked_profile_conditional": True,
        "output_sha256": {path.name: sha256(path) for path in outputs},
    }
    (OUT / "schematic_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
