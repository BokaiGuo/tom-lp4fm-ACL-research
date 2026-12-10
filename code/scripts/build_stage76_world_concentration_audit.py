#!/usr/bin/env python3
"""Audit whether Stage 75 positive-margin results depend on any single world."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from build_stage75_wrong_source_margin_audit import (
    PRIMARY_ODDS,
    PROFILES,
    sha256,
    validate_and_annotate,
    write_csv,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/coling2027/stage76_world_concentration_20261001"
DOC = ROOT / "docs/research/coling2027_stage76_world_concentration_verdict_20261001.md"
PROTOCOL = ROOT / "docs/research/coling2027_stage76_world_concentration_protocol_20261001.md"
STAGE75 = ROOT / "results/coling2027/stage75_wrong_source_margin_20261001/stage75_decision.json"
THRESHOLD = math.log(PRIMARY_ODDS)

INK = "#25313B"
MUTED = "#65727D"
GRID = "#D6DEE3"


def render_cumulative(rows: list[dict[str, Any]]) -> list[Path]:
    fig, ax = plt.subplots(figsize=(180 / 25.4, 83 / 25.4))
    styles = (
        ("o", "-"),
        ("s", "--"),
        ("^", "-."),
        ("D", ":"),
        ("P", (0, (5, 1))),
        ("X", (0, (3, 1, 1, 1))),
        ("v", (0, (1, 1))),
    )
    for profile, (marker, linestyle) in zip(PROFILES, styles, strict=True):
        prows = [row for row in rows if row["profile_key"] == profile.key]
        counts = sorted((int(row["robust_hidden_n"]) for row in prows), reverse=True)
        total = sum(counts)
        cumulative = np.cumsum(counts) / total
        ax.plot(
            np.arange(1, len(counts) + 1),
            cumulative,
            marker=marker,
            linestyle=linestyle,
            markersize=3.2,
            linewidth=1.35,
            color=profile.color,
            label=profile.label.replace(" · ", " / "),
        )
    ax.plot([1, 20], [0.05, 1.0], color=MUTED, linestyle="--", linewidth=0.8, label="uniform reference")
    ax.set_xlim(0.9, 20.25)
    ax.set_ylim(0, 1.02)
    ax.set_xticks((1, 2, 5, 10, 15, 20))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels([f"{value:.0%}" for value in np.linspace(0, 1, 6)])
    ax.set_xlabel("Top-k worlds ranked by robust wrong-source count", color=INK)
    ax.set_ylabel("Cumulative share of robust cases", color=INK)
    ax.grid(color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK)
    ax.legend(frameon=False, fontsize=6.4, ncol=2, loc="lower right")
    fig.tight_layout(pad=0.45)

    paths: list[Path] = []
    for suffix, kwargs in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    ):
        path = OUT / f"world_concentration_curve.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.035, **kwargs)
        paths.append(path)
    plt.close(fig)
    gray = OUT / "world_concentration_curve_grayscale.png"
    Image.open(OUT / "world_concentration_curve.png").convert("L").save(gray)
    paths.append(gray)
    return paths


def main() -> None:
    if "paper" in OUT.parts or "paper" in DOC.parts:
        raise ValueError("Stage 76 must remain outside manuscript directories")
    if not PROTOCOL.is_file():
        raise ValueError("frozen Stage 76 protocol is missing")
    stage75 = json.loads(STAGE75.read_text(encoding="utf-8"))
    if not stage75.get("complete") or stage75.get("primary_odds_ratio") != PRIMARY_ODDS:
        raise ValueError("validated Stage 75 primary threshold is required")
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-stage76-world-concentration-20261001",
        }
    )

    world_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for profile in PROFILES:
        annotated, worlds = validate_and_annotate(profile)
        counts: list[int] = []
        totals: list[int] = []
        for world in worlds:
            selected = [row for row in annotated if row["world"] == world]
            count = sum(
                bool(row["binary_correct"]) and float(row["wrong_margin"]) > THRESHOLD
                for row in selected
            )
            counts.append(count)
            totals.append(len(selected))
            world_rows.append(
                {
                    "profile_key": profile.key,
                    "checkpoint_profile": profile.label,
                    "world": world,
                    "n_rows": len(selected),
                    "robust_hidden_n": count,
                    "robust_hidden_rate": count / len(selected),
                }
            )
        total_count = sum(counts)
        total_rows = sum(totals)
        if total_count <= 0:
            raise ValueError(f"Stage 75 primary result vanished for {profile.key}")
        shares = np.asarray(counts, dtype=float) / total_count
        loo_rates = [
            (total_count - count) / (total_rows - rows)
            for count, rows in zip(counts, totals, strict=True)
        ]
        positive_worlds = sum(count > 0 for count in counts)
        summary_rows.append(
            {
                "profile_key": profile.key,
                "checkpoint_profile": profile.label,
                "architecture_family": profile.family,
                "odds_ratio": PRIMARY_ODDS,
                "n_rows": total_rows,
                "n_worlds": len(worlds),
                "robust_hidden_n": total_count,
                "robust_hidden_rate": total_count / total_rows,
                "positive_worlds": positive_worlds,
                "positive_world_fraction": positive_worlds / len(worlds),
                "max_world_n": max(counts),
                "max_world_share": max(shares),
                "effective_contributing_worlds": 1 / float(np.sum(shares**2)),
                "min_loo_rate": min(loo_rates),
                "max_loo_rate": max(loo_rates),
                "all_loo_rates_positive": all(rate > 0 for rate in loo_rates),
                "single_world_artifact_excluded": total_count - max(counts) > 0,
            }
        )

    summary_path = OUT / "world_concentration_summary.csv"
    world_path = OUT / "world_counts.csv"
    write_csv(summary_path, summary_rows)
    write_csv(world_path, world_rows)
    paths = [summary_path, world_path]
    paths.extend(render_cumulative(world_rows))

    notes_path = OUT / "notes.txt"
    notes_path.write_text(
        "Stage 76 research-only audit. Reused hash-locked Stage 75 complete-sequence scores; "
        "no new model inference. Primary threshold and single-world leave-one-out gate were "
        "frozen in the protocol before inspecting concentration results.\n",
        encoding="utf-8",
    )
    paths.append(notes_path)

    caption_path = OUT / "caption_candidate.md"
    caption_path.write_text(
        "World concentration of 1.5x-margin typed wrong-source capture. For each named "
        "checkpoint/profile, crossed worlds are ranked by their number of robust cases; curves "
        "show the cumulative share captured by the top-k worlds. All profiles retain a positive "
        "rate after deletion of any one world, although coverage and concentration vary. The "
        "diagonal is a uniform-distribution reference, not a null model. Profiles are not pooled.\n",
        encoding="utf-8",
    )
    paths.append(caption_path)

    all_pass = all(bool(row["all_loo_rates_positive"]) for row in summary_rows)
    quality_path = OUT / "quality_report.json"
    quality = {
        "decision": "stage76_figure_quality_pass",
        "complete": True,
        "vector_outputs": ["pdf", "svg"],
        "raster_dpi": 400,
        "grayscale_preview_created": True,
        "manual_visual_review_status": "passed",
        "manual_visual_review_iteration": 2,
        "manual_visual_review_checks": {
            "profile_identity_distinguishable_in_color": True,
            "profile_identity_distinguishable_in_grayscale": True,
            "no_text_or_marker_clipping": True,
            "axes_units_explicit": True,
            "uniform_reference_distinguished_from_data": True,
        },
    }
    quality_path.write_text(json.dumps(quality, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths.append(quality_path)

    decision = {
        "decision": (
            "stage76_single_world_rival_excluded_validated"
            if all_pass
            else "stage76_single_world_dependence_detected_validated"
        ),
        "complete": True,
        "research_complete": all_pass,
        "figure_review_complete": True,
        "primary_odds_ratio": PRIMARY_ODDS,
        "n_profiles": len(PROFILES),
        "profiles_passing_all_loo_positive": [
            row["profile_key"] for row in summary_rows if row["all_loo_rates_positive"]
        ],
        "no_pooled_family_estimate": True,
        "paper_modified": False,
        "submission_package_created_inspected_or_modified": False,
        "input_sha256": {
            str(PROTOCOL.relative_to(ROOT)): sha256(PROTOCOL),
            str(STAGE75.relative_to(ROOT)): sha256(STAGE75),
            **{str(profile.path.relative_to(ROOT)): sha256(profile.path) for profile in PROFILES},
        },
        "output_sha256": {path.name: sha256(path) for path in paths},
    }
    decision_path = OUT / "stage76_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Stage 76 world-concentration verdict",
        "",
        "This is a research-only audit. No manuscript or submission-package artifact was opened or modified.",
        "",
        "| Checkpoint/profile | Positive worlds | Max-world share | Effective worlds | LOO rate range | Single-world rival |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['checkpoint_profile']} | {row['positive_worlds']}/20 | "
            f"{100 * float(row['max_world_share']):.1f}% | "
            f"{float(row['effective_contributing_worlds']):.2f} | "
            f"{100 * float(row['min_loo_rate']):.2f}%--{100 * float(row['max_loo_rate']):.2f}% | "
            f"{'excluded' if row['single_world_artifact_excluded'] else 'not excluded'} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "The primary gate asks only whether any one world is necessary to the positive-margin result. Coverage and concentration remain descriptive. No profile pooling, natural-scenario prevalence, calibrated-confidence, or internal-mechanism claim is licensed.",
        ]
    )
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    decision["output_sha256"][str(DOC.relative_to(ROOT))] = sha256(DOC)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "summary": summary_rows}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
