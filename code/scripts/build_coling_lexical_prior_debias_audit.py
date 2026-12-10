#!/usr/bin/env python3
"""Audit whether global answer-token preferences explain typed source gaps.

For each held-out crossed world, token effects are estimated on the other 39
worlds with a two-way additive model over typed role and answer token. Only the
token component is removed before recomputing binary and four-way correctness.
This is a post-hoc robustness diagnostic, not a new confirmatory estimand.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import build_coling_accuracy_source_identifiability as core


ROLES = core.KINDS
MODEL_ARGS = {
    "Qwen2.5-7B Instruct": "qwen25_7b",
    "Qwen2.5-3B Instruct": "qwen25_3b",
    "Qwen3-0.6B": "qwen3_06b",
    "Llama-3.2-3B Instruct": "llama32_3b",
}
MODEL_SHORT = {
    "Qwen2.5-7B Instruct": "Qwen2.5-7B",
    "Qwen2.5-3B Instruct": "Qwen2.5-3B",
    "Qwen3-0.6B": "Qwen3-0.6B",
    "Llama-3.2-3B Instruct": "Llama-3.2-3B",
}
RAW_COLOR = "#777777"
ADJUSTED_COLOR = "#0072B2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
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


def fit_token_effects(
    rows: list[dict[str, str]], tokens: list[str]
) -> tuple[dict[str, float], float]:
    role_reference = ROLES[0]
    token_reference = tokens[0]
    design: list[list[float]] = []
    targets: list[float] = []
    for row in rows:
        scores = core.candidate_scores(row)
        answers = core.candidate_answers(row)
        row_mean = float(np.mean(list(scores.values())))
        for role in ROLES:
            vector = [1.0]
            vector.extend(float(role == value) for value in ROLES if value != role_reference)
            vector.extend(float(answers[role] == value) for value in tokens if value != token_reference)
            design.append(vector)
            targets.append(scores[role] - row_mean)
    matrix = np.asarray(design, dtype=np.float64)
    values = np.asarray(targets, dtype=np.float64)
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, values, rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError(f"rank-deficient lexical model: {rank} != {matrix.shape[1]}")
    raw_effects = {token_reference: 0.0}
    offset = 1 + len(ROLES) - 1
    for index, token in enumerate(token for token in tokens if token != token_reference):
        raw_effects[token] = float(coefficients[offset + index])
    center = float(np.mean(list(raw_effects.values())))
    effects = {token: value - center for token, value in raw_effects.items()}
    condition_number = float(singular.max() / singular.min())
    return effects, condition_number


def classify_scores(scores: dict[str, float]) -> dict[str, object]:
    belief = scores["queried_belief"]
    maximum = max(scores.values())
    winners = sorted(role for role, score in scores.items() if score == maximum)
    winner = winners[0] if len(winners) == 1 else "tie:" + "+".join(winners)
    binary = int(belief > scores["reality"])
    typed = int(belief > max(scores[role] for role in ROLES if role != "queried_belief"))
    return {
        "binary_correct": binary,
        "typed_correct": typed,
        "hidden_wrong_source": int(binary == 1 and typed == 0),
        "winner": winner,
        "tied": len(winners) > 1,
    }


def bootstrap_rates(
    rows: list[dict[str, object]], seed: int, n_resamples: int
) -> dict[str, float]:
    by_world: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_world[str(row["world_id"])].append(row)
    worlds = sorted(by_world)
    counts = np.asarray([
        [
            len(by_world[world]),
            sum(int(row["raw_hidden_wrong_source"]) for row in by_world[world]),
            sum(int(row["adjusted_hidden_wrong_source"]) for row in by_world[world]),
        ]
        for world in worlds
    ], dtype=np.int64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(worlds), size=(n_resamples, len(worlds)))
    sampled = counts[indices].sum(axis=1)
    raw = sampled[:, 1] / sampled[:, 0]
    adjusted = sampled[:, 2] / sampled[:, 0]
    difference = adjusted - raw
    raw_low, raw_high = np.quantile(raw, [0.025, 0.975])
    adjusted_low, adjusted_high = np.quantile(adjusted, [0.025, 0.975])
    difference_low, difference_high = np.quantile(difference, [0.025, 0.975])
    return {
        "raw_hidden_ci_low": float(raw_low),
        "raw_hidden_ci_high": float(raw_high),
        "adjusted_hidden_ci_low": float(adjusted_low),
        "adjusted_hidden_ci_high": float(adjusted_high),
        "adjusted_minus_raw_ci_low": float(difference_low),
        "adjusted_minus_raw_ci_high": float(difference_high),
    }


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", metadata={"Software": "ToM lexical-prior audit"})


def plot_gap(summary: list[dict[str, object]], output: Path) -> None:
    models = list(MODEL_ARGS)
    y = np.arange(len(models))[::-1]
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    for yi, model in zip(y, models):
        row = next(row for row in summary if row["model"] == model)
        raw = 100.0 * float(row["raw_hidden_wrong_source_rate"])
        adjusted = 100.0 * float(row["adjusted_hidden_wrong_source_rate"])
        low = 100.0 * float(row["adjusted_hidden_ci_low"])
        high = 100.0 * float(row["adjusted_hidden_ci_high"])
        ax.plot([raw, adjusted], [yi, yi], color="#BBBBBB", linewidth=1.4, zorder=1)
        ax.scatter([raw], [yi], color=RAW_COLOR, s=20, marker="o", label="Raw" if yi == y[0] else None, zorder=2)
        ax.errorbar(adjusted, yi, xerr=[[adjusted - low], [high - adjusted]], fmt="D",
                    color=ADJUSTED_COLOR, markerfacecolor="white", markersize=4.5,
                    linewidth=1.0, capsize=2, label="LOO lexical-debiased (95% world CI)" if yi == y[0] else None,
                    zorder=3)
    ax.set_yticks(y, [MODEL_SHORT[model] for model in models])
    ax.set_xlabel("Binary-correct but typed-wrong rows (%)")
    ax.set_xlim(left=0)
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.5)
    ax.legend(frameon=False, fontsize=6.3, loc="upper right")
    ax.tick_params(labelsize=6.7, length=2)
    fig.tight_layout()
    save_figure(fig, output / "raw_vs_lexical_debiased_gap")
    plt.close(fig)


def plot_biases(bias_rows: list[dict[str, object]], output: Path) -> None:
    models = list(MODEL_ARGS)
    tokens = sorted({str(row["answer_token"]) for row in bias_rows})
    x = np.arange(len(tokens))
    fig, panels = plt.subplots(2, 2, figsize=(7.05, 4.0), sharex=True, sharey=True)
    for ax, model in zip(panels.flat, models):
        subset = {str(row["answer_token"]): row for row in bias_rows if row["model"] == model}
        means = np.asarray([float(subset[token]["mean_token_effect"]) for token in tokens])
        lows = np.asarray([float(subset[token]["min_token_effect"]) for token in tokens])
        highs = np.asarray([float(subset[token]["max_token_effect"]) for token in tokens])
        ax.axhline(0, color="#777777", linewidth=0.65, linestyle="--")
        ax.errorbar(x, means, yerr=[means - lows, highs - means], fmt="o",
                    color=ADJUSTED_COLOR, markersize=3.5, linewidth=0.9, capsize=2)
        ax.set_title(MODEL_SHORT[model], fontsize=8)
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.45)
        ax.tick_params(labelsize=6.2, length=2)
    for ax in panels[-1, :]:
        ax.set_xticks(x, tokens, rotation=35, ha="right")
        ax.set_xlabel("Answer token")
    for ax in panels[:, 0]:
        ax.set_ylabel("Estimated token effect\n(centered log probability)")
    fig.tight_layout()
    save_figure(fig, output / "lexical_token_effect_ranges")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    for argument in MODEL_ARGS.values():
        parser.add_argument("--" + argument.replace("_", "-"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()

    print(
        "Audit purpose: test whether the binary-versus-typed measurement gap "
        "survives removal of global answer-token effects estimated without the held-out world."
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {model: Path(getattr(args, argument)) for model, argument in MODEL_ARGS.items()}
    input_hashes = {str(path): sha256(path) for path in paths.values()}

    summaries: list[dict[str, object]] = []
    row_results: list[dict[str, object]] = []
    fold_biases: list[dict[str, object]] = []
    balance_rows: list[dict[str, object]] = []
    id_sets: dict[str, set[str]] = {}
    prompt_sets: dict[str, set[str]] = {}
    for model_index, (model, path) in enumerate(paths.items()):
        rows = read_csv(path)
        if len(rows) != 2640:
            raise ValueError(f"{path}: expected 2640 rows, found {len(rows)}")
        id_sets[model] = {row["stimulus_id"] for row in rows}
        prompt_sets[model] = {row["stimulus_id"] + ":" + row["prompt_sha256"] for row in rows}
        worlds = sorted({row["crossed_item_id"] for row in rows})
        if len(worlds) != 40:
            raise ValueError(f"{path}: expected 40 worlds, found {len(worlds)}")
        tokens = sorted({token for row in rows for token in core.candidate_answers(row).values()})
        if any(len(set(core.candidate_answers(row).values())) != 4 for row in rows):
            raise ValueError(f"{path}: non-unique candidate strings")

        if model_index == 0:
            for token in tokens:
                for role in ROLES:
                    role_rows = [row for row in rows if core.candidate_answers(row)[role] == token]
                    balance_rows.append({
                        "answer_token": token,
                        "typed_role": role,
                        "n_prompt_rows": len(role_rows),
                        "n_unique_worlds": len({row["crossed_item_id"] for row in role_rows}),
                    })

        model_results: list[dict[str, object]] = []
        condition_numbers = []
        for omitted_world in worlds:
            training = [row for row in rows if row["crossed_item_id"] != omitted_world]
            held_out = [row for row in rows if row["crossed_item_id"] == omitted_world]
            token_effects, condition_number = fit_token_effects(training, tokens)
            condition_numbers.append(condition_number)
            for token, effect in token_effects.items():
                fold_biases.append({
                    "model": model,
                    "omitted_world_id": omitted_world,
                    "answer_token": token,
                    "token_effect": effect,
                    "design_condition_number": condition_number,
                })
            for row in held_out:
                raw_metrics = core.classify(row)
                raw_scores = core.candidate_scores(row)
                answers = core.candidate_answers(row)
                adjusted_scores = {
                    role: raw_scores[role] - token_effects[answers[role]] for role in ROLES
                }
                adjusted_metrics = classify_scores(adjusted_scores)
                record = {
                    "model": model,
                    "stimulus_id": row["stimulus_id"],
                    "world_id": omitted_world,
                    "pressure_type": row["pressure_type"],
                    "context_target_tokens": int(row["context_target_tokens"]),
                    "linguistic_axis": row["linguistic_axis"],
                    "linguistic_arm": row["linguistic_arm"],
                    "raw_binary_correct": int(raw_metrics["binary_correct"]),
                    "raw_typed_correct": int(raw_metrics["typed_correct"]),
                    "raw_hidden_wrong_source": int(raw_metrics["hidden_wrong_source"]),
                    "raw_winner": raw_metrics["winner"],
                    "adjusted_binary_correct": int(adjusted_metrics["binary_correct"]),
                    "adjusted_typed_correct": int(adjusted_metrics["typed_correct"]),
                    "adjusted_hidden_wrong_source": int(adjusted_metrics["hidden_wrong_source"]),
                    "adjusted_winner": adjusted_metrics["winner"],
                    "adjusted_tied": int(adjusted_metrics["tied"]),
                }
                model_results.append(record)
                row_results.append(record)

        n = len(model_results)
        raw_binary = sum(int(row["raw_binary_correct"]) for row in model_results)
        raw_typed = sum(int(row["raw_typed_correct"]) for row in model_results)
        raw_hidden = sum(int(row["raw_hidden_wrong_source"]) for row in model_results)
        adjusted_binary = sum(int(row["adjusted_binary_correct"]) for row in model_results)
        adjusted_typed = sum(int(row["adjusted_typed_correct"]) for row in model_results)
        adjusted_hidden = sum(int(row["adjusted_hidden_wrong_source"]) for row in model_results)
        adjusted_winners = Counter(
            str(row["adjusted_winner"]) for row in model_results
            if int(row["adjusted_hidden_wrong_source"])
        )
        intervals = bootstrap_rates(
            model_results, seed=6801 + model_index, n_resamples=args.bootstrap_samples
        )
        summaries.append({
            "model": model,
            "n_rows": n,
            "n_worlds": len(worlds),
            "n_answer_tokens": len(tokens),
            "raw_binary_correct_rate": raw_binary / n,
            "raw_typed_correct_rate": raw_typed / n,
            "raw_hidden_wrong_source_rate": raw_hidden / n,
            "adjusted_binary_correct_rate": adjusted_binary / n,
            "adjusted_typed_correct_rate": adjusted_typed / n,
            "adjusted_hidden_wrong_source_rate": adjusted_hidden / n,
            "adjusted_minus_raw_hidden_rate": (adjusted_hidden - raw_hidden) / n,
            **intervals,
            "adjusted_hidden_winner_reality_n": adjusted_winners["reality"],
            "adjusted_hidden_winner_other_agent_n": adjusted_winners["other_agent"],
            "adjusted_hidden_winner_object_distractor_n": adjusted_winners["object_distractor"],
            "adjusted_hidden_winner_tie_n": sum(
                count for winner, count in adjusted_winners.items() if winner.startswith("tie:")
            ),
            "adjusted_tie_rows": sum(int(row["adjusted_tied"]) for row in model_results),
            "maximum_design_condition_number": max(condition_numbers),
            "minimum_design_condition_number": min(condition_numbers),
        })

    bias_summary: list[dict[str, object]] = []
    for model in MODEL_ARGS:
        for token in sorted({str(row["answer_token"]) for row in fold_biases if row["model"] == model}):
            values = np.asarray([
                float(row["token_effect"]) for row in fold_biases
                if row["model"] == model and row["answer_token"] == token
            ])
            bias_summary.append({
                "model": model,
                "answer_token": token,
                "n_leave_one_world_out_fits": len(values),
                "mean_token_effect": float(values.mean()),
                "std_token_effect": float(values.std(ddof=1)),
                "min_token_effect": float(values.min()),
                "max_token_effect": float(values.max()),
            })

    summary_path = output / "lexical_debias_summary.csv"
    row_path = output / "lexical_debias_row_results.csv"
    fold_path = output / "lexical_token_effects_by_fold.csv"
    bias_path = output / "lexical_token_effect_summary.csv"
    balance_path = output / "token_role_balance.csv"
    write_csv(summary_path, summaries)
    write_csv(row_path, row_results)
    write_csv(fold_path, fold_biases)
    write_csv(bias_path, bias_summary)
    write_csv(balance_path, balance_rows)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "coling-lexical-prior-20260930",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    })
    plot_gap(summaries, output)
    plot_biases(bias_summary, output)

    ids_align = len({frozenset(values) for values in id_sets.values()}) == 1
    prompts_align = len({frozenset(values) for values in prompt_sets.values()}) == 1
    all_adjusted_positive = all(float(row["adjusted_hidden_ci_low"]) > 0 for row in summaries)
    decision = {
        "decision": (
            "typed_source_gap_survives_loo_lexical_prior_debias"
            if ids_align and prompts_align and all_adjusted_positive
            else "lexical_prior_debias_incomplete_or_gap_not_stable"
        ),
        "complete": ids_align and prompts_align and all(int(row["n_rows"]) == 2640 for row in summaries),
        "analysis_role": "post_hoc_robustness_diagnostic",
        "n_models": len(MODEL_ARGS),
        "n_worlds_per_model": 40,
        "n_rows_per_model": 2640,
        "n_answer_tokens": len({str(row["answer_token"]) for row in balance_rows}),
        "score_ids_align": ids_align,
        "prompt_hashes_align": prompts_align,
        "all_adjusted_hidden_gap_world_ci_lower_bounds_positive": all_adjusted_positive,
        "method": (
            "For each held-out world, fit centered candidate log probability to additive typed-role "
            "and lexical-token effects on the other 39 worlds; subtract only the centered token "
            "effect and recompute binary and four-way typed correctness."
        ),
        "input_sha256": input_hashes,
        "data_output_sha256": {
            path.name: sha256(path)
            for path in (summary_path, row_path, fold_path, bias_path, balance_path)
        },
        "allowed_now": (
            "Report that the binary-correct/typed-wrong gap remains positive after a leave-one-world-out "
            "additive global answer-token debias diagnostic in the four tested Instruct checkpoints."
        ),
        "forbidden_now": (
            "Do not claim all lexical confounds are eliminated, that token debiasing is a causal correction, "
            "or that the result generalizes beyond the tested candidate interface."
        ),
    }
    decision_path = output / "lexical_prior_debias_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

