#!/usr/bin/env python3
"""Render the nine-setting accuracy/source-identifiability evidence figure."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/coling2027/claim_evidence_matrix_20260930/source_identifiability_evidence.csv"
QWEN = ROOT / "runs/stage62_qwen25_3b_independent_topology_20260930/qwen25_3b_stage58_scores.csv"
LLAMA = ROOT / "runs/stage65_llama32_3b_cross_family_20260930/llama32_3b_stage58_scores.csv"
MANIFEST = ROOT / "results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl"
OUT = ROOT / "results/coling2027/source_identifiability_figure_20260930"

ORDER = (
    "stage48_instruct",
    "stage58_independent_instruct",
    "multitoken_independent_instruct",
    "stage59_base",
    "stage60_independent_base",
    "multitoken_independent_base",
    "stage62_independent_3b_instruct",
    "stage63_qwen3_06b",
    "stage65_llama32_3b_instruct",
)

DISPLAY = {
    "stage48_instruct": "Qwen2.5-7B Instruct · 30w/single",
    "stage58_independent_instruct": "Qwen2.5-7B Instruct · 40w/single",
    "multitoken_independent_instruct": "Qwen2.5-7B Instruct · 20w/full seq",
    "stage59_base": "Qwen2.5-7B Base · 30w/single",
    "stage60_independent_base": "Qwen2.5-7B Base · 40w/single",
    "multitoken_independent_base": "Qwen2.5-7B Base · 20w/full seq",
    "stage62_independent_3b_instruct": "Qwen2.5-3B Instruct · 40w/single",
    "stage63_qwen3_06b": "Qwen3-0.6B · 40w/single",
    "stage65_llama32_3b_instruct": "Llama-3.2-3B Instruct · 40w/single",
}

BLUE = "#0072B2"
ORANGE = "#D55E00"
TEAL = "#009E73"
INK = "#25313B"
MUTED = "#65727D"
GRID = "#D9E0E4"
ROW_BAND = "#F5F7F8"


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
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def classify(row: dict[str, str]) -> dict[str, Any]:
    scores = {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }
    maximum = max(scores.values())
    winners = sorted(key for key, value in scores.items() if value == maximum)
    winner = winners[0] if len(winners) == 1 else "tie:" + "+".join(winners)
    binary = int(scores["queried_belief"] > scores["reality"])
    typed = int(
        scores["queried_belief"]
        > max(value for key, value in scores.items() if key != "queried_belief")
    )
    return {
        "scores": scores,
        "winner": winner,
        "binary_correct": binary,
        "typed_correct": typed,
        "binding_margin": scores["queried_belief"]
        - max(value for key, value in scores.items() if key != "queried_belief"),
    }


def select_matched_examples() -> list[dict[str, Any]]:
    qwen = {row["stimulus_id"]: row for row in read_csv(QWEN)}
    llama = {row["stimulus_id"]: row for row in read_csv(LLAMA)}
    manifest = {
        row["stimulus_id"]: row
        for row in (
            json.loads(line)
            for line in MANIFEST.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    if set(qwen) != set(llama) or set(qwen) != set(manifest):
        raise ValueError("matched-example inputs do not have identical stimulus IDs")

    directions = (
        ("Qwen typed-correct; Llama hidden wrong-source", 1, 0),
        ("Llama typed-correct; Qwen hidden wrong-source", 0, 1),
    )
    selected: list[dict[str, Any]] = []
    used_worlds: set[str] = set()
    for label, qwen_typed, llama_typed in directions:
        candidates: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
        for stimulus_id in sorted(qwen):
            q_metrics = classify(qwen[stimulus_id])
            l_metrics = classify(llama[stimulus_id])
            if not (
                q_metrics["binary_correct"] == 1
                and l_metrics["binary_correct"] == 1
                and q_metrics["typed_correct"] == qwen_typed
                and l_metrics["typed_correct"] == llama_typed
                and "tie:" not in q_metrics["winner"]
                and "tie:" not in l_metrics["winner"]
            ):
                continue
            hidden_metrics = l_metrics if llama_typed == 0 else q_metrics
            if hidden_metrics["winner"] != "other_agent":
                continue
            clarity = min(
                abs(float(q_metrics["binding_margin"])),
                abs(float(l_metrics["binding_margin"])),
            )
            candidates.append((clarity, stimulus_id, q_metrics, l_metrics))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        choice = next(
            item
            for item in candidates
            if manifest[item[1]]["crossed_item_id"] not in used_worlds
        )
        clarity, stimulus_id, q_metrics, l_metrics = choice
        meta = manifest[stimulus_id]
        used_worlds.add(meta["crossed_item_id"])
        selected.append(
            {
                "selection_direction": label,
                "selection_rule": (
                    "largest minimum absolute typed margin among both-binary-correct, "
                    "typed-correctness-discordant, non-tied rows with other-agent capture"
                ),
                "selection_clarity": clarity,
                "stimulus_id": stimulus_id,
                "crossed_item_id": meta["crossed_item_id"],
                "pressure_type": meta["pressure_type"],
                "context_target_tokens": meta["context_target_tokens"],
                "linguistic_axis": meta["linguistic_axis"],
                "linguistic_arm": meta["linguistic_arm"],
                "description_text": meta["description_text"],
                "target_block": meta["target_block"],
                "candidate_answers_json": meta["candidate_answers_json"],
                "qwen_metrics": q_metrics,
                "llama_metrics": l_metrics,
            }
        )
    return selected


def write_examples(examples: list[dict[str, Any]]) -> None:
    flat: list[dict[str, Any]] = []
    for example in examples:
        base = {
            key: value
            for key, value in example.items()
            if key not in {"qwen_metrics", "llama_metrics"}
        }
        for model_key, model_name in (
            ("qwen_metrics", "Qwen2.5-3B-Instruct"),
            ("llama_metrics", "Llama-3.2-3B-Instruct"),
        ):
            metrics = example[model_key]
            flat.append(
                {
                    **base,
                    "model": model_name,
                    "binary_correct": metrics["binary_correct"],
                    "typed_correct": metrics["typed_correct"],
                    "typed_winner": metrics["winner"],
                    "binding_margin": metrics["binding_margin"],
                    **{
                        f"{key}_logprob": value
                        for key, value in metrics["scores"].items()
                    },
                }
            )
    write_csv(OUT / "matched_examples.csv", flat)

    lines = [
        "# Matched accuracy/source-identifiability examples",
        "",
        "These examples are illustrative, not inferential. They are selected by a frozen, "
        "deterministic clarity rule after the aggregate analysis: among identical prompts "
        "where both checkpoints pass the binary belief-versus-reality comparison but only "
        "one passes typed-source control, choose the non-tied other-agent-capture row with "
        "the largest minimum absolute typed margin in each direction.",
        "",
    ]
    for index, example in enumerate(examples, start=1):
        lines.extend(
            [
                f"## Example {index}: {example['selection_direction']}",
                "",
                f"- Stimulus: `{example['stimulus_id']}`",
                f"- Pressure / length: `{example['pressure_type']}` / "
                f"`{example['context_target_tokens']}`",
                f"- Linguistic cell: `{example['linguistic_axis']}` / "
                f"`{example['linguistic_arm']}`",
                f"- Candidate mapping: `{example['candidate_answers_json']}`",
                "",
                "| Checkpoint | Binary correct | Typed correct | Typed winner | Typed margin |",
                "|---|---:|---:|---|---:|",
            ]
        )
        for model_key, model_name in (
            ("qwen_metrics", "Qwen2.5-3B-Instruct"),
            ("llama_metrics", "Llama-3.2-3B-Instruct"),
        ):
            metrics = example[model_key]
            lines.append(
                f"| {model_name} | {metrics['binary_correct']} | "
                f"{metrics['typed_correct']} | `{metrics['winner']}` | "
                f"{float(metrics['binding_margin']):+.3f} |"
            )
        lines.extend(
            [
                "",
                "Description:",
                "",
                f"> {example['description_text']}",
                "",
                "Target block:",
                "",
                "```text",
                str(example["target_block"]),
                "```",
                "",
            ]
        )
    (OUT / "matched_examples.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if "paper" in OUT.parts:
        raise ValueError("research-only figure must not write into a manuscript directory")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = read_csv(SOURCE)
    by_dataset = {row["dataset"]: row for row in raw}
    if set(by_dataset) != set(ORDER):
        raise ValueError(f"expected exactly nine frozen settings, got {sorted(by_dataset)}")
    rows = [by_dataset[key] for key in ORDER]
    for row in rows:
        binary = float(row["binary_correct_rate"])
        typed = float(row["typed_correct_rate"])
        hidden = float(row["hidden_wrong_source_rate"])
        if not math.isclose(binary - typed, hidden, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"accuracy/source nesting failed for {row['dataset']}")
        if float(row["hidden_ci_low"]) <= 0:
            raise ValueError(f"non-positive hidden-gap lower bound for {row['dataset']}")

    y = np.arange(len(rows))
    binary = np.asarray([float(row["binary_correct_rate"]) for row in rows])
    typed = np.asarray([float(row["typed_correct_rate"]) for row in rows])
    hidden = np.asarray([float(row["hidden_wrong_source_rate"]) for row in rows])
    low = np.asarray([float(row["hidden_ci_low"]) for row in rows])
    high = np.asarray([float(row["hidden_ci_high"]) for row in rows])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-source-identifiability-20260930",
        }
    )
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(178 / 25.4, 92 / 25.4),
        gridspec_kw={"width_ratios": [1.45, 1.0]},
        constrained_layout=True,
    )
    for ax in (ax_a, ax_b):
        for index in range(len(rows)):
            if index % 2 == 0:
                ax.axhspan(index - 0.46, index + 0.46, color=ROW_BAND, zorder=0)

    for yi, left, right in zip(y, typed, binary, strict=True):
        ax_a.plot([left, right], [yi, yi], color=GRID, linewidth=2.0, zorder=1)
    ax_a.scatter(binary, y, s=29, color=BLUE, marker="o", label="Binary correct", zorder=3)
    ax_a.scatter(
        typed,
        y,
        s=31,
        facecolor="white",
        edgecolor=ORANGE,
        linewidth=1.25,
        marker="D",
        label="Typed-source correct",
        zorder=3,
    )
    for yi, b_value, t_value in zip(y, binary, typed, strict=True):
        ax_a.text(
            (b_value + t_value) / 2,
            yi - 0.22,
            f"+{(b_value - t_value) * 100:.1f} pp",
            fontsize=6.1,
            color=MUTED,
            ha="center",
            va="center",
        )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([DISPLAY[row["dataset"]] for row in rows], fontsize=6.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1.0)
    ax_a.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_a.set_xlabel("Correct-response rate", fontsize=7.5)
    ax_a.set_title("A   Binary versus typed-source correctness", loc="left", fontsize=8.0, fontweight="bold", color=INK)
    ax_a.legend(frameon=False, fontsize=6.8, loc="lower right", ncol=2, handletextpad=0.4, columnspacing=0.9)

    ax_b.errorbar(
        hidden,
        y,
        xerr=np.vstack([hidden - low, high - hidden]),
        fmt="o",
        color=TEAL,
        markerfacecolor=TEAL,
        markeredgecolor="white",
        markeredgewidth=0.6,
        markersize=5.0,
        linewidth=1.25,
        capsize=2.0,
        zorder=3,
    )
    ax_b.axvline(0, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([])
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.01, 0.40)
    ax_b.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_b.set_xlabel("Hidden wrong-source rate\n(95% world-bootstrap CI)", fontsize=7.0)
    ax_b.set_title("B   Positive gap in all nine settings", loc="left", fontsize=8.0, fontweight="bold", color=INK)

    for ax in (ax_a, ax_b):
        ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
        ax.tick_params(axis="x", labelsize=6.8, length=2.5, width=0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(INK)

    figure_paths = []
    export_options = (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    )
    for suffix, kwargs in export_options:
        path = OUT / f"source_identifiability_cross_family.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.025, **kwargs)
        figure_paths.append(path)
    plt.close(fig)

    snapshot = [
        {
            "display_label": DISPLAY[row["dataset"]],
            **row,
            "accuracy_inflation": float(row["binary_correct_rate"])
            - float(row["typed_correct_rate"]),
        }
        for row in rows
    ]
    write_csv(OUT / "figure_data.csv", snapshot)
    examples = select_matched_examples()
    write_examples(examples)

    decision = {
        "decision": "source_identifiability_cross_family_figure_validated",
        "complete": True,
        "n_settings": len(rows),
        "n_matched_examples": len(examples),
        "all_hidden_gap_ci_lower_bounds_positive": all(value > 0 for value in low),
        "includes_qwen_and_llama": {row["checkpoint"].split("-")[0] for row in rows}
        >= {"Qwen2.5", "Llama"},
        "claim": (
            "Binary belief-versus-reality accuracy exceeds typed-source correctness in all "
            "nine tested settings, with positive world-bootstrap lower bounds."
        ),
        "scope_boundary": (
            "Tested forced-choice Qwen and Llama checkpoints only; no internal causal or "
            "natural-language prevalence claim."
        ),
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (SOURCE, QWEN, LLAMA, MANIFEST)
        },
        "output_sha256": {
            path.name: sha256(path)
            for path in (
                *figure_paths,
                OUT / "figure_data.csv",
                OUT / "matched_examples.csv",
                OUT / "matched_examples.md",
            )
        },
    }
    (OUT / "figure_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
