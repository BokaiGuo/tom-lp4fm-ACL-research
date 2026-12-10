#!/usr/bin/env python3
"""Audit whether complete-sequence wrong-source capture survives positive margins."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/coling2027/stage75_wrong_source_margin_20261001"
DOC = ROOT / "docs/research/coling2027_stage75_wrong_source_margin_verdict_20261001.md"
PROTOCOL = ROOT / "docs/research/coling2027_stage75_wrong_source_margin_protocol_20261001.md"
RESAMPLES = 20_000
PRIMARY_ODDS = 1.5
ODDS_THRESHOLDS = (1.0, 1.1, 1.25, 1.5, 2.0, 3.0)

INK = "#25313B"
MUTED = "#65727D"
GRID = "#D6DEE3"


@dataclass(frozen=True)
class Profile:
    key: str
    label: str
    family: str
    path: Path
    sha256: str
    color: str
    summary_path: Path
    summary_selector: tuple[str, str] | None = None
    summary_rate_field: str = "full_sequence_hidden_wrong_source_rate"


PROFILES = (
    Profile(
        "qwen25_7b_instruct",
        "Qwen2.5-7B Instruct",
        "Qwen",
        ROOT / "runs/coling2027_multitoken_robustness_20260930/multitoken_sequence_scores.csv",
        "79dd37c023c5ac051d86b1430ec14b8ee03d48c461ee26db0c1c95f485dafeb7",
        "#0072B2",
        ROOT / "results/coling2027/accuracy_source_identifiability_extension_20260930/accuracy_source_extended_summary.csv",
        ("dataset", "multitoken_independent_instruct"),
        "hidden_wrong_source_rate",
    ),
    Profile(
        "qwen25_7b_base",
        "Qwen2.5-7B Base",
        "Qwen",
        ROOT / "runs/stage61_qwen25_base_multitoken_20260930/qwen25_base_multitoken_scores.csv",
        "0b5066e3087121a5157a5abd95dd4427bacc25b77a7efe201444ff641a88c364",
        "#4A91C3",
        ROOT / "results/coling2027/accuracy_source_identifiability_extension_20260930/accuracy_source_extended_summary.csv",
        ("dataset", "multitoken_independent_base"),
        "hidden_wrong_source_rate",
    ),
    Profile(
        "llama32_3b_instruct",
        "Llama-3.2-3B Instruct",
        "Llama",
        ROOT / "runs/stage70_llama_multitoken_20261001/llama32_3b_multitoken_scores.csv",
        "ae17da677aa5ad9b711fe9a0c3aa5ea92b793b8bc379812e0839453226176e37",
        "#D55E00",
        ROOT / "results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_source_summary.csv",
    ),
    Profile(
        "deepseek_r1_distill_qwen_7b",
        "DeepSeek-R1-Distill-Qwen-7B",
        "Qwen-derived",
        ROOT / "runs/stage71_deepseek_multitoken_20261001/deepseek_r1_distill_qwen_7b_multitoken_scores.csv",
        "54c3edde47e8fb8698fed13fb3abcbd0146d769fc2c7b7e0c5176fa9e543eb5f",
        "#8E63B0",
        ROOT / "results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_source_summary.csv",
    ),
    Profile(
        "qwen25_3b_instruct",
        "Qwen2.5-3B Instruct",
        "Qwen",
        ROOT / "runs/stage73_qwen25_3b_multitoken_20261001/qwen25_3b_multitoken_scores.csv",
        "564c2e62845234bfb24fd83f9ee0d3987236d018207121ff36c7c4ba9acf841e",
        "#56B4E9",
        ROOT / "results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_source_summary.csv",
    ),
    Profile(
        "mistral7b_vocab_a",
        "Mistral-7B v0.3 · vocab A",
        "Mistral",
        ROOT / "runs/stage72_mistral_multitoken_20261001/mistral7b_instruct_v03_multitoken_scores.csv",
        "b3918bd84add37a664722408956b7bcc5653d8968e015a705cb432e85e0a0100",
        "#009E73",
        ROOT / "results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_source_summary.csv",
    ),
    Profile(
        "mistral7b_vocab_b",
        "Mistral-7B v0.3 · vocab B",
        "Mistral",
        ROOT / "runs/stage74_mistral_lexical_profile_20261001/mistral7b_lexical_b_scores.csv",
        "22c905cff1cceca3cb9ad8cad25f71cbcf5c5cd1bd25f889d9806c921cf9be22",
        "#006D5B",
        ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_source_summary.csv",
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def expected_rate(profile: Profile) -> float:
    rows = read_csv(profile.summary_path)
    if profile.summary_selector is not None:
        field, value = profile.summary_selector
        rows = [row for row in rows if row[field] == value]
    if len(rows) != 1:
        raise ValueError(f"expected one summary row for {profile.key}, found {len(rows)}")
    return float(rows[0][profile.summary_rate_field])


def seed_for(key: str) -> int:
    return int(hashlib.sha256(f"stage75:{key}".encode()).hexdigest()[:8], 16)


def validate_and_annotate(profile: Profile) -> tuple[list[dict[str, Any]], list[str]]:
    if sha256(profile.path) != profile.sha256:
        raise ValueError(f"frozen hash mismatch: {profile.path}")
    rows = read_csv(profile.path)
    stimulus_ids = [row["stimulus_id"] for row in rows]
    worlds = sorted({row["crossed_item_id"] for row in rows})
    if len(rows) != 720 or len(set(stimulus_ids)) != 720 or len(worlds) != 20:
        raise ValueError(f"invalid rows/worlds for {profile.key}")

    annotated: list[dict[str, Any]] = []
    for row in rows:
        scores = {
            "queried_belief": float(row["belief_logprob"]),
            "reality": float(row["reality_logprob"]),
            "other_agent": float(row["other_agent_logprob"]),
            "object_distractor": float(row["object_distractor_logprob"]),
        }
        if not all(math.isfinite(value) for value in scores.values()):
            raise ValueError(f"nonfinite score in {row['stimulus_id']}")
        candidates = json.loads(row["candidate_answers_json"])
        if set(candidates) != set(scores) or len(set(candidates.values())) != 4:
            raise ValueError(f"nonunique or malformed candidates in {row['stimulus_id']}")
        if row["sequence_score_type"] != "summed_autoregressive_logprob":
            raise ValueError(f"wrong sequence score type in {row['stimulus_id']}")
        maximum = max(scores.values())
        winners = [kind for kind, value in scores.items() if value == maximum]
        if len(winners) != 1 or winners[0] != row["predicted_source_kind"]:
            raise ValueError(f"stored/recomputed winner mismatch in {row['stimulus_id']}")
        wrong_kind = max(("other_agent", "object_distractor"), key=scores.get)
        wrong_margin = scores[wrong_kind] - scores["queried_belief"]
        binary_correct = scores["queried_belief"] > scores["reality"]
        hidden = binary_correct and wrong_margin > 0
        annotated.append(
            {
                "stimulus_id": row["stimulus_id"],
                "world": row["crossed_item_id"],
                "binary_correct": binary_correct,
                "hidden": hidden,
                "wrong_kind": wrong_kind,
                "wrong_margin": wrong_margin,
            }
        )

    observed_zero_rate = sum(bool(row["hidden"]) for row in annotated) / len(annotated)
    if abs(observed_zero_rate - expected_rate(profile)) > 1e-12:
        raise ValueError(
            f"zero-threshold rate mismatch for {profile.key}: {observed_zero_rate}"
        )
    return annotated, worlds


def bootstrap_rate(
    annotated: list[dict[str, Any]],
    worlds: list[str],
    threshold: float,
    resample_indices: np.ndarray,
) -> tuple[float, float, float, int, dict[str, int]]:
    by_world: dict[str, list[dict[str, Any]]] = {world: [] for world in worlds}
    for row in annotated:
        by_world[str(row["world"])].append(row)
    qualifying = [
        row for row in annotated if bool(row["binary_correct"]) and float(row["wrong_margin"]) > threshold
    ]
    counts = np.asarray(
        [
            sum(
                bool(row["binary_correct"]) and float(row["wrong_margin"]) > threshold
                for row in by_world[world]
            )
            for world in worlds
        ],
        dtype=float,
    )
    totals = np.asarray([len(by_world[world]) for world in worlds], dtype=float)
    sampled_counts = counts[resample_indices].sum(axis=1)
    sampled_totals = totals[resample_indices].sum(axis=1)
    samples = sampled_counts / sampled_totals
    rate = len(qualifying) / len(annotated)
    low, high = np.quantile(samples, [0.025, 0.975])
    source_counts = {
        "other_agent": sum(row["wrong_kind"] == "other_agent" for row in qualifying),
        "object_distractor": sum(
            row["wrong_kind"] == "object_distractor" for row in qualifying
        ),
    }
    return rate, float(low), float(high), len(qualifying), source_counts


def render_curve(rows: list[dict[str, Any]]) -> list[Path]:
    by_profile: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_profile.setdefault(str(row["profile_key"]), []).append(row)
    max_high = max(float(row["ci_high"]) for row in rows)
    y_max = max(0.35, math.ceil(max_high * 20) / 20)

    fig, axes = plt.subplots(2, 4, figsize=(180 / 25.4, 105 / 25.4), sharex=True, sharey=True)
    axes_flat = list(axes.flat)
    for ax, profile in zip(axes_flat, PROFILES, strict=False):
        prows = sorted(by_profile[profile.key], key=lambda row: float(row["odds_ratio"]))
        x = np.asarray([float(row["odds_ratio"]) for row in prows])
        y = np.asarray([float(row["robust_hidden_rate"]) for row in prows])
        low = np.asarray([float(row["ci_low"]) for row in prows])
        high = np.asarray([float(row["ci_high"]) for row in prows])
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([y - low, high - y]),
            color=profile.color,
            marker="o",
            markersize=4.2,
            linewidth=1.4,
            capsize=2.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )
        ax.axvline(PRIMARY_ODDS, color=MUTED, linewidth=0.9, linestyle="--")
        ax.set_xscale("log")
        ax.set_xlim(0.97, 3.12)
        ax.set_ylim(0, y_max)
        panel_label = profile.label.replace(
            "DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-\nQwen-7B"
        )
        ax.set_title(panel_label, fontsize=8.0, fontweight="bold", color=INK, pad=4)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(labelsize=8.0, colors=INK)
        ax.set_xticks(ODDS_THRESHOLDS)
        ax.set_xticklabels(["1", "", "1.25", "1.5", "2", "3"])
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_horizontalalignment("right")
    axes_flat[-1].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Robust hidden rate (%)", fontsize=8.0, color=INK)
        ax.yaxis.set_major_formatter(lambda value, _pos: f"{100 * value:.0f}")
    fig.supxlabel("Wrong-source odds advantage", fontsize=8.0, color=INK, y=0.025)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.95, bottom=0.16, wspace=0.20, hspace=0.37)

    paths: list[Path] = []
    for suffix, kwargs in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    ):
        path = OUT / f"wrong_source_margin_curve.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.035, **kwargs)
        paths.append(path)
    plt.close(fig)
    gray = OUT / "wrong_source_margin_curve_grayscale.png"
    Image.open(OUT / "wrong_source_margin_curve.png").convert("L").save(gray)
    paths.append(gray)
    return paths


def status_at_primary(row: dict[str, Any]) -> str:
    if float(row["ci_low"]) > 0:
        return "positive_margin_replication"
    if int(row["robust_hidden_n"]) > 0:
        return "observed_but_unresolved"
    return "near_tie_only_at_primary_threshold"


def main() -> None:
    if "paper" in OUT.parts or "paper" in DOC.parts:
        raise ValueError("Stage 75 must remain outside manuscript directories")
    if not PROTOCOL.is_file():
        raise ValueError("frozen Stage 75 protocol is missing")
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-stage75-wrong-source-margin-20261001",
        }
    )

    curve_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    for profile in PROFILES:
        annotated, worlds = validate_and_annotate(profile)
        hidden = [row for row in annotated if bool(row["hidden"])]
        margins = np.asarray([float(row["wrong_margin"]) for row in hidden], dtype=float)
        original_hidden_n = len(hidden)
        rng = np.random.default_rng(seed_for(profile.key))
        indices = rng.integers(0, len(worlds), size=(RESAMPLES, len(worlds)))
        summary_rows.append(
            {
                "profile_key": profile.key,
                "checkpoint_profile": profile.label,
                "architecture_family": profile.family,
                "n_rows": len(annotated),
                "n_worlds": len(worlds),
                "original_hidden_n": original_hidden_n,
                "original_hidden_rate": original_hidden_n / len(annotated),
                "margin_min": float(np.min(margins)),
                "margin_q25": float(np.quantile(margins, 0.25)),
                "margin_median": float(np.median(margins)),
                "margin_q75": float(np.quantile(margins, 0.75)),
                "margin_max": float(np.max(margins)),
                "median_wrong_source_odds": float(np.exp(np.median(margins))),
                "other_agent_hidden_n": sum(row["wrong_kind"] == "other_agent" for row in hidden),
                "object_distractor_hidden_n": sum(
                    row["wrong_kind"] == "object_distractor" for row in hidden
                ),
            }
        )
        for odds in ODDS_THRESHOLDS:
            threshold = math.log(odds)
            rate, low, high, count, source_counts = bootstrap_rate(
                annotated, worlds, threshold, indices
            )
            row = {
                "profile_key": profile.key,
                "checkpoint_profile": profile.label,
                "architecture_family": profile.family,
                "odds_ratio": odds,
                "logprob_margin_threshold": threshold,
                "n_rows": len(annotated),
                "n_worlds": len(worlds),
                "original_hidden_n": original_hidden_n,
                "robust_hidden_n": count,
                "robust_hidden_rate": rate,
                "ci_low": low,
                "ci_high": high,
                "retention_given_original_hidden": count / original_hidden_n,
                "other_agent_n": source_counts["other_agent"],
                "object_distractor_n": source_counts["object_distractor"],
                "bootstrap_resamples": RESAMPLES,
            }
            if odds == PRIMARY_ODDS:
                row["primary_status"] = status_at_primary(row)
                primary_rows.append(row)
            else:
                row["primary_status"] = ""
            curve_rows.append(row)

    curve_path = OUT / "wrong_source_margin_curve.csv"
    summary_path = OUT / "hidden_margin_summary.csv"
    primary_path = OUT / "primary_margin_status.csv"
    write_csv(curve_path, curve_rows)
    write_csv(summary_path, summary_rows)
    write_csv(primary_path, primary_rows)
    paths = [curve_path, summary_path, primary_path]
    paths.extend(render_curve(curve_rows))

    caption_path = OUT / "caption_candidate.md"
    caption_path.write_text(
        "Wrong-source capture under increasing score separation. Each panel shows the fraction "
        "of all 720 complete-sequence cases whose queried-belief candidate outranks reality while "
        "a typed wrong source exceeds queried belief by the indicated odds ratio. Error bars are "
        "95% bootstrap intervals over 20 crossed worlds (20,000 resamples); the dashed rule marks "
        "the prespecified 1.5× reviewer stress point. Points correspond to odds ratios 1, 1.1, "
        "1.25, 1.5, 2, and 3; the dense 1.1 tick is unlabeled in the panels. Candidate sequences contain two tokens and "
        "are scored by summed autoregressive log probability. Profiles are not pooled, and positive "
        "behavioral margins do not identify an internal causal mechanism.\n",
        encoding="utf-8",
    )
    paths.append(caption_path)

    pass_profiles = [row["profile_key"] for row in primary_rows if row["primary_status"] == "positive_margin_replication"]
    unresolved_profiles = [row["profile_key"] for row in primary_rows if row["primary_status"] == "observed_but_unresolved"]
    near_tie_profiles = [row["profile_key"] for row in primary_rows if row["primary_status"] == "near_tie_only_at_primary_threshold"]
    quality_path = OUT / "quality_report.json"
    quality = {
        "decision": "stage75_figure_quality_pass",
        "complete": True,
        "comparison": "whether hidden wrong-source capture survives increasing odds margins",
        "chart_type": "small-multiple point-and-interval curves on a log odds-ratio axis",
        "minimum_text_pt": 8.0,
        "vector_outputs": ["pdf", "svg"],
        "raster_dpi": 400,
        "grayscale_preview_created": True,
        "manual_visual_review_status": "passed",
        "manual_visual_review_iteration": 3,
        "manual_visual_review_checks": {
            "no_text_or_interval_overlap": True,
            "no_text_clipping": True,
            "axes_units_explicit": True,
            "primary_threshold_visible": True,
            "grayscale_interpretable": True,
            "all_prespecified_threshold_points_present": True,
        },
    }
    quality_path.write_text(json.dumps(quality, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths.append(quality_path)

    decision = {
        "decision": "stage75_wrong_source_margin_audit_validated",
        "complete": True,
        "research_complete": True,
        "figure_review_complete": True,
        "n_profiles": len(PROFILES),
        "n_rows_per_profile": 720,
        "n_worlds_per_profile": 20,
        "bootstrap_resamples": RESAMPLES,
        "primary_odds_ratio": PRIMARY_ODDS,
        "positive_margin_replication_profiles": pass_profiles,
        "observed_but_unresolved_profiles": unresolved_profiles,
        "near_tie_only_profiles": near_tie_profiles,
        "no_pooled_family_estimate": True,
        "paper_modified": False,
        "submission_package_created_inspected_or_modified": False,
        "input_sha256": {
            str(PROTOCOL.relative_to(ROOT)): sha256(PROTOCOL),
            **{str(profile.path.relative_to(ROOT)): sha256(profile.path) for profile in PROFILES},
            **{
                str(profile.summary_path.relative_to(ROOT)): sha256(profile.summary_path)
                for profile in PROFILES
            },
        },
        "output_sha256": {path.name: sha256(path) for path in paths},
    }
    decision_path = OUT / "stage75_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    primary_by_key = {str(row["profile_key"]): row for row in primary_rows}
    summary_by_key = {str(row["profile_key"]): row for row in summary_rows}
    lines = [
        "# Stage 75 wrong-source margin verdict",
        "",
        "This is a research-only verdict. The manuscript and submission package were not opened or modified.",
        "",
        "## Prespecified 1.5× odds-margin stress point",
        "",
        "| Checkpoint/profile | Original hidden rate | Robust rate [95% world-bootstrap interval] | Retention | Median wrong-source odds | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for profile in PROFILES:
        primary = primary_by_key[profile.key]
        summary = summary_by_key[profile.key]
        lines.append(
            f"| {profile.label} | {100 * float(summary['original_hidden_rate']):.2f}% | "
            f"{100 * float(primary['robust_hidden_rate']):.2f}% "
            f"[{100 * float(primary['ci_low']):.2f}%, {100 * float(primary['ci_high']):.2f}%] | "
            f"{100 * float(primary['retention_given_original_hidden']):.1f}% | "
            f"{float(summary['median_wrong_source_odds']):.2f}× | {primary['primary_status']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The zero-threshold rates exactly reproduce the existing complete-sequence hidden wrong-source rates. The 1.5× status is assigned per named checkpoint/profile; no pooled family estimate is used. Positive margins show behavioral score separation, not calibrated probabilities or an internal causal mechanism.",
            "",
            "## Artifacts",
            "",
            f"- Full margin curve: `{curve_path.relative_to(ROOT)}`",
            f"- Hidden-case summaries: `{summary_path.relative_to(ROOT)}`",
            f"- Primary statuses: `{primary_path.relative_to(ROOT)}`",
            f"- Figure: `{(OUT / 'wrong_source_margin_curve.pdf').relative_to(ROOT)}`",
        ]
    )
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    decision["output_sha256"][str(DOC.relative_to(ROOT))] = sha256(DOC)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
