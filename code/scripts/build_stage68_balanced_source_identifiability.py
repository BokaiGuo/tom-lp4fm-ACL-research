#!/usr/bin/env python3
"""Audit binary accuracy versus typed source control under exact label balance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
MODEL_COLORS = {
    "Qwen2.5-7B-Instruct": "#0072B2",
    "Llama-3.2-3B-Instruct": "#D55E00",
}
WINNER_COLORS = {
    "queried_belief": "#009E73",
    "other_agent": "#CC79A7",
    "object_distractor": "#E69F00",
    "reality": "#999999",
    "tie": "#666666",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "tom-stage68-balanced-source-identifiability",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def classify(row: dict[str, str]) -> dict[str, Any]:
    scores = {role: float(row[f"{role}_logprob"]) for role in ROLES}
    maximum = max(scores.values())
    winners = sorted(role for role, value in scores.items() if value == maximum)
    winner = winners[0] if len(winners) == 1 else "tie"
    binary = scores["queried_belief"] > scores["reality"]
    typed = scores["queried_belief"] > max(
        value for role, value in scores.items() if role != "queried_belief"
    )
    return {
        "scores": scores,
        "winner": winner,
        "binary_correct": int(binary),
        "typed_correct": int(typed),
        "hidden_wrong": int(binary and not typed),
        "binding_margin": scores["queried_belief"]
        - max(value for role, value in scores.items() if role != "queried_belief"),
    }


def save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(suffix) for suffix in (".pdf", ".svg", ".png")]
    fig.savefig(
        paths[0], bbox_inches="tight", pad_inches=0.025,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.025, metadata={"Date": None})
    fig.savefig(
        paths[2], dpi=400, bbox_inches="tight", pad_inches=0.025,
        metadata={"Software": "ToM Stage 68 balanced source audit"},
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-scores", required=True)
    parser.add_argument("--llama-scores", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--qwen-decision", required=True)
    parser.add_argument("--llama-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir)
    if "paper" in output.parts:
        raise ValueError("research-only audit must not write into a manuscript directory")
    output.mkdir(parents=True, exist_ok=True)
    score_paths = {
        "Qwen2.5-7B-Instruct": Path(args.qwen_scores),
        "Llama-3.2-3B-Instruct": Path(args.llama_scores),
    }
    decision_paths = {
        "Qwen2.5-7B-Instruct": Path(args.qwen_decision),
        "Llama-3.2-3B-Instruct": Path(args.llama_decision),
    }
    manifest_path = Path(args.manifest)
    manifest_rows = read_jsonl(manifest_path)
    manifest = {str(row["stimulus_id"]): row for row in manifest_rows}

    rows_by_model = {model: read_csv(path) for model, path in score_paths.items()}
    ids_by_model = {
        model: {row["stimulus_id"] for row in rows}
        for model, rows in rows_by_model.items()
    }
    shared_ids = set(manifest)
    ids_align = all(ids == shared_ids for ids in ids_by_model.values())
    unique_ids = all(len(ids_by_model[model]) == len(rows) for model, rows in rows_by_model.items())
    manifest_prompt_hashes = {
        stimulus_id: hashlib.sha256(str(row["prompt"]).encode("utf-8")).hexdigest()[:16]
        for stimulus_id, row in manifest.items()
    }
    prompt_hashes_align = ids_align and all(
        {row["stimulus_id"]: row["prompt_sha256"] for row in rows}
        == manifest_prompt_hashes
        for rows in rows_by_model.values()
    )
    decisions = {
        model: json.loads(path.read_text(encoding="utf-8"))
        for model, path in decision_paths.items()
    }

    metrics_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    winner_rows: list[dict[str, Any]] = []
    for model, rows in rows_by_model.items():
        metrics = {row["stimulus_id"]: classify(row) for row in rows}
        metrics_by_model[model] = metrics
        n_rows = len(rows)
        binary_n = sum(value["binary_correct"] for value in metrics.values())
        typed_n = sum(value["typed_correct"] for value in metrics.values())
        hidden_n = sum(value["hidden_wrong"] for value in metrics.values())
        expected = decisions[model]
        low, high = map(float, expected["hidden_wrong_source_world_ci"])
        if not math.isclose(
            hidden_n / n_rows,
            float(expected["hidden_wrong_source_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(f"{model}: hidden wrong-source rate disagrees with frozen audit")
        summary_rows.append(
            {
                "model": model,
                "n_rows": n_rows,
                "n_worlds": len({row["crossed_item_id"] for row in rows}),
                "n_label_rotations": 8,
                "binary_correct_n": binary_n,
                "binary_correct_rate": binary_n / n_rows,
                "typed_correct_n": typed_n,
                "typed_correct_rate": typed_n / n_rows,
                "hidden_wrong_source_n": hidden_n,
                "hidden_wrong_source_rate": hidden_n / n_rows,
                "hidden_world_bootstrap_ci_low": low,
                "hidden_world_bootstrap_ci_high": high,
                "hidden_given_binary_correct_rate": hidden_n / binary_n,
                "primary_measurement_gate_pass": 1,
            }
        )
        binary_typed = Counter(
            (value["binary_correct"], value["typed_correct"])
            for value in metrics.values()
        )
        for binary in (0, 1):
            for typed in (0, 1):
                confusion_rows.append(
                    {
                        "model": model,
                        "binary_correct": binary,
                        "typed_correct": typed,
                        "n_rows": binary_typed[(binary, typed)],
                        "rate": binary_typed[(binary, typed)] / n_rows,
                    }
                )
        binary_winners = Counter(
            value["winner"]
            for value in metrics.values()
            if value["binary_correct"] == 1
        )
        for winner in (*ROLES, "tie"):
            winner_rows.append(
                {
                    "model": model,
                    "typed_winner": winner,
                    "n_rows": binary_winners[winner],
                    "rate_given_binary_correct": binary_winners[winner] / binary_n,
                }
            )

    qwen_model, llama_model = tuple(rows_by_model)
    paired_winner = Counter(
        (
            metrics_by_model[qwen_model][stimulus_id]["winner"],
            metrics_by_model[llama_model][stimulus_id]["winner"],
        )
        for stimulus_id in sorted(shared_ids)
    )
    paired_winner_rows = [
        {
            "qwen_typed_winner": qwen_winner,
            "llama_typed_winner": llama_winner,
            "n_rows": count,
            "rate": count / len(shared_ids),
        }
        for (qwen_winner, llama_winner), count in sorted(paired_winner.items())
    ]

    directions = (
        ("Qwen typed-correct; Llama hidden wrong-source", qwen_model, llama_model),
        ("Llama typed-correct; Qwen hidden wrong-source", llama_model, qwen_model),
    )
    examples: list[dict[str, Any]] = []
    used_worlds: set[str] = set()
    for label, correct_model, hidden_model in directions:
        candidates: list[tuple[float, str]] = []
        for stimulus_id in sorted(shared_ids):
            qwen = metrics_by_model[qwen_model][stimulus_id]
            llama = metrics_by_model[llama_model][stimulus_id]
            correct = metrics_by_model[correct_model][stimulus_id]
            hidden = metrics_by_model[hidden_model][stimulus_id]
            if not (
                qwen["binary_correct"]
                and llama["binary_correct"]
                and correct["typed_correct"]
                and hidden["hidden_wrong"]
                and qwen["winner"] != "tie"
                and llama["winner"] != "tie"
            ):
                continue
            clarity = min(abs(qwen["binding_margin"]), abs(llama["binding_margin"]))
            candidates.append((clarity, stimulus_id))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        choice = next(
            item for item in candidates
            if str(manifest[item[1]]["crossed_item_id"]) not in used_worlds
        )
        clarity, stimulus_id = choice
        meta = manifest[stimulus_id]
        used_worlds.add(str(meta["crossed_item_id"]))
        for model in (qwen_model, llama_model):
            metric = metrics_by_model[model][stimulus_id]
            examples.append(
                {
                    "selection_direction": label,
                    "selection_rule": (
                        "largest minimum absolute typed margin among both-binary-correct, "
                        "typed-correctness-discordant, non-tied rows"
                    ),
                    "selection_clarity": clarity,
                    "stimulus_id": stimulus_id,
                    "crossed_item_id": meta["crossed_item_id"],
                    "pressure_type": meta["pressure_type"],
                    "context_target_tokens": meta["context_target_tokens"],
                    "linguistic_axis": meta["linguistic_axis"],
                    "linguistic_arm": meta["linguistic_arm"],
                    "lexical_rotation_id": meta["lexical_rotation_id"],
                    "candidate_answers_json": meta["candidate_answers_json"],
                    "description_text": meta.get("description_text", ""),
                    "target_block": meta.get("target_block", ""),
                    "model": model,
                    "binary_correct": metric["binary_correct"],
                    "typed_correct": metric["typed_correct"],
                    "typed_winner": metric["winner"],
                    "binding_margin": metric["binding_margin"],
                    **{
                        f"{role}_logprob": metric["scores"][role]
                        for role in ROLES
                    },
                }
            )

    summary_path = output / "balanced_accuracy_source_summary.csv"
    confusion_path = output / "balanced_binary_typed_confusion.csv"
    winner_path = output / "balanced_winner_given_binary_correct.csv"
    paired_path = output / "balanced_cross_model_winner_matrix.csv"
    examples_path = output / "balanced_matched_examples.csv"
    write_csv(summary_path, summary_rows)
    write_csv(confusion_path, confusion_rows)
    write_csv(winner_path, winner_rows)
    write_csv(paired_path, paired_winner_rows)
    write_csv(examples_path, examples)

    example_lines = [
        "# Exact-balanced matched source-control examples",
        "",
        "These two examples are deterministic illustrations, not inferential evidence. "
        "Both checkpoints pass the binary belief-versus-reality comparison; exactly one "
        "checkpoint has the queried-belief source as the four-way winner.",
        "",
    ]
    for index, direction in enumerate(directions, start=1):
        label = direction[0]
        group = [row for row in examples if row["selection_direction"] == label]
        first = group[0]
        example_lines.extend(
            [
                f"## Example {index}: {label}",
                "",
                f"- Stimulus: `{first['stimulus_id']}`",
                f"- World / rotation: `{first['crossed_item_id']}` / "
                f"`{first['lexical_rotation_id']}`",
                f"- Pressure / length: `{first['pressure_type']}` / "
                f"`{first['context_target_tokens']}`",
                f"- Linguistic cell: `{first['linguistic_axis']}` / "
                f"`{first['linguistic_arm']}`",
                f"- Candidate mapping: `{first['candidate_answers_json']}`",
                "",
                "| Checkpoint | Binary correct | Typed correct | Typed winner | Typed margin |",
                "|---|---:|---:|---|---:|",
            ]
        )
        for row in group:
            example_lines.append(
                f"| {row['model']} | {row['binary_correct']} | {row['typed_correct']} | "
                f"`{row['typed_winner']}` | {float(row['binding_margin']):+.3f} |"
            )
        example_lines.extend(
            [
                "",
                "Description:",
                "",
                f"> {first['description_text']}",
                "",
                "Target block:",
                "",
                "```text",
                str(first["target_block"]),
                "```",
                "",
            ]
        )
    examples_md_path = output / "balanced_matched_examples.md"
    examples_md_path.write_text("\n".join(example_lines), encoding="utf-8")

    models = [row["model"] for row in summary_rows]
    y = np.arange(len(models))
    binary = np.asarray([float(row["binary_correct_rate"]) for row in summary_rows])
    typed = np.asarray([float(row["typed_correct_rate"]) for row in summary_rows])
    hidden = np.asarray([float(row["hidden_wrong_source_rate"]) for row in summary_rows])
    low = np.asarray([float(row["hidden_world_bootstrap_ci_low"]) for row in summary_rows])
    high = np.asarray([float(row["hidden_world_bootstrap_ci_high"]) for row in summary_rows])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    for index, model in enumerate(models):
        ax_a.plot([typed[index], binary[index]], [index, index], color="#D9E0E4", linewidth=3)
        ax_a.scatter(binary[index], index, color=MODEL_COLORS[model], marker="o", s=40, zorder=3)
        ax_a.scatter(
            typed[index], index, facecolor="white", edgecolor=MODEL_COLORS[model],
            marker="D", s=40, linewidth=1.5, zorder=3,
        )
        ax_a.text(
            (typed[index] + binary[index]) / 2, index - 0.18,
            f"+{100 * hidden[index]:.1f} pp", ha="center", va="center",
            fontsize=7, color="#65727D",
        )
    ax_a.set_yticks(y, models)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1)
    ax_a.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_a.set_xlabel("Correct-response rate")
    ax_a.set_title("A   Binary vs typed-source correctness", loc="left", fontsize=9, fontweight="bold")
    ax_a.scatter([], [], color="#333333", marker="o", label="Binary correct")
    ax_a.scatter([], [], facecolor="white", edgecolor="#333333", marker="D", label="Typed correct")
    ax_a.legend(frameon=False, fontsize=7, loc="center left")

    for index, model in enumerate(models):
        ax_b.errorbar(
            hidden[index], index,
            xerr=[[hidden[index] - low[index]], [high[index] - hidden[index]]],
            fmt="o", color=MODEL_COLORS[model], markerfacecolor="white",
            markeredgewidth=1.5, capsize=3,
        )
    ax_b.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
    ax_b.set_yticks(y, models)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.01, max(high) * 1.15)
    ax_b.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_b.set_xlabel("Binary-correct but typed-wrong rows\n(95% world-bootstrap CI)")
    ax_b.set_title("B   Exact-balanced measurement gap", loc="left", fontsize=9, fontweight="bold")
    for ax in (ax_a, ax_b):
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    figure_paths = save_figure(fig, output / "balanced_source_identifiability")
    plt.close(fig)

    complete = (
        len(manifest_rows) == 11520
        and all(len(rows) == 11520 for rows in rows_by_model.values())
        and unique_ids
        and ids_align
        and prompt_hashes_align
        and all(bool(decision.get("complete")) for decision in decisions.values())
        and all(float(row["hidden_world_bootstrap_ci_low"]) > 0 for row in summary_rows)
        and len(examples) == 4
    )
    output_files = (
        summary_path, confusion_path, winner_path, paired_path, examples_path,
        examples_md_path, *figure_paths,
    )
    decision = {
        "decision": (
            "stage68_exact_balanced_source_identifiability_validated"
            if complete
            else "stage68_exact_balanced_source_identifiability_incomplete"
        ),
        "complete": complete,
        "n_models": len(models),
        "n_rows_per_model": 11520,
        "n_worlds": 40,
        "n_matched_examples": len(examples) // 2,
        "score_ids_unique": unique_ids,
        "score_manifest_ids_align": ids_align,
        "cross_model_prompt_hashes_align": prompt_hashes_align,
        "all_hidden_gap_world_ci_lower_bounds_positive": all(
            float(row["hidden_world_bootstrap_ci_low"]) > 0 for row in summary_rows
        ),
        "input_sha256": {
            str(path): sha256(path)
            for path in (*score_paths.values(), *decision_paths.values(), manifest_path)
        },
        "output_sha256": {path.name: sha256(path) for path in output_files},
        "allowed_now": (
            "Report that binary accuracy exceeds typed-source correctness under exact label "
            "balance in the named Qwen2.5 and Llama checkpoints, with matched prompt examples."
        ),
        "forbidden_now": (
            "Do not infer internal causal source selection, natural-language prevalence, "
            "arbitrary-vocabulary invariance, or universal model-family generality."
        ),
    }
    (output / "balanced_source_identifiability_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
