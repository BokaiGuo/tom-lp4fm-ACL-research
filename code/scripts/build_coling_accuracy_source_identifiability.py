#!/usr/bin/env python3
"""Audit binary false-belief accuracy against typed source-control correctness."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


KINDS = ("queried_belief", "reality", "other_agent", "object_distractor")
EXPECTED_ROWS = {
    "stage48_instruct": 1980,
    "stage58_independent_instruct": 2640,
    "stage59_base": 1980,
    "multitoken_independent_instruct": 720,
}
CHECKPOINTS = {
    "stage48_instruct": "Qwen2.5-7B-Instruct",
    "stage58_independent_instruct": "Qwen2.5-7B-Instruct",
    "stage59_base": "Qwen2.5-7B-Base",
    "multitoken_independent_instruct": "Qwen2.5-7B-Instruct",
}
SCORING = {
    "stage48_instruct": "single_token_logprob",
    "stage58_independent_instruct": "single_token_logprob",
    "stage59_base": "single_token_logprob",
    "multitoken_independent_instruct": "summed_sequence_logprob",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile of empty sample")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def candidate_scores(row: dict[str, str]) -> dict[str, float]:
    return {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }


def candidate_answers(row: dict[str, str]) -> dict[str, str]:
    return {
        "queried_belief": row["belief_answer"],
        "reality": row["reality_answer"],
        "other_agent": row["other_agent_answer"],
        "object_distractor": row["distractor_answer"],
    }


def classify(row: dict[str, str]) -> dict[str, object]:
    scores = candidate_scores(row)
    values = list(scores.values())
    finite = all(math.isfinite(value) for value in values)
    tied = len(set(values)) != len(values)
    maximum = max(values)
    winners = sorted(kind for kind, score in scores.items() if score == maximum)
    winner = winners[0] if len(winners) == 1 else "tie:" + "+".join(winners)
    belief = scores["queried_belief"]
    binary = int(belief > scores["reality"])
    typed = int(belief > max(scores[k] for k in KINDS if k != "queried_belief"))
    hidden = int(binary == 1 and typed == 0)
    answers = candidate_answers(row)
    return {
        "finite": finite,
        "tied": tied,
        "candidate_strings_unique": len(set(answers.values())) == len(answers),
        "binary_correct": binary,
        "typed_correct": typed,
        "hidden_wrong_source": hidden,
        "winner": winner,
        "severity": max(scores[k] for k in KINDS if k != "queried_belief") - belief,
        "scores": scores,
        "answers": answers,
    }


def cluster_bootstrap(
    annotated: list[tuple[dict[str, str], dict[str, object]]],
    seed: int,
    n_resamples: int = 10_000,
) -> tuple[float, float]:
    clusters: dict[str, list[int]] = defaultdict(list)
    for row, metrics in annotated:
        cluster = row["crossed_item_id"]
        clusters[cluster].append(int(metrics["hidden_wrong_source"]))
    cluster_values = [sum(values) / len(values) for values in clusters.values()]
    rng = random.Random(seed)
    boot = [
        sum(rng.choice(cluster_values) for _ in cluster_values) / len(cluster_values)
        for _ in range(n_resamples)
    ]
    return quantile(boot, 0.025), quantile(boot, 0.975)


def aggregate(
    dataset: str,
    annotated: list[tuple[dict[str, str], dict[str, object]]],
    seed: int,
) -> dict[str, object]:
    n_rows = len(annotated)
    binary_n = sum(int(metrics["binary_correct"]) for _, metrics in annotated)
    typed_n = sum(int(metrics["typed_correct"]) for _, metrics in annotated)
    hidden_n = sum(int(metrics["hidden_wrong_source"]) for _, metrics in annotated)
    winner_counts = Counter(
        str(metrics["winner"])
        for _, metrics in annotated
        if int(metrics["hidden_wrong_source"])
    )
    ci_low, ci_high = cluster_bootstrap(annotated, seed)
    tie_excluded = [pair for pair in annotated if not bool(pair[1]["tied"])]
    tie_excluded_ci_low, tie_excluded_ci_high = cluster_bootstrap(
        tie_excluded, seed + 1000
    )
    return {
        "dataset": dataset,
        "checkpoint": CHECKPOINTS[dataset],
        "scoring": SCORING[dataset],
        "n_rows": n_rows,
        "n_unique_stimulus_ids": len({row["stimulus_id"] for row, _ in annotated}),
        "n_worlds": len({row["crossed_item_id"] for row, _ in annotated}),
        "n_nonfinite_rows": sum(not bool(metrics["finite"]) for _, metrics in annotated),
        "n_tie_rows": sum(bool(metrics["tied"]) for _, metrics in annotated),
        "n_nonunique_candidate_rows": sum(
            not bool(metrics["candidate_strings_unique"]) for _, metrics in annotated
        ),
        "n_nesting_violations": sum(
            int(metrics["typed_correct"]) > int(metrics["binary_correct"])
            for _, metrics in annotated
        ),
        "binary_correct_n": binary_n,
        "binary_correct_rate": binary_n / n_rows,
        "typed_correct_n": typed_n,
        "typed_correct_rate": typed_n / n_rows,
        "hidden_wrong_source_n": hidden_n,
        "hidden_wrong_source_rate": hidden_n / n_rows,
        "hidden_given_binary_correct_rate": hidden_n / binary_n if binary_n else "",
        "accuracy_inflation": binary_n / n_rows - typed_n / n_rows,
        "cluster_bootstrap_ci_low": ci_low,
        "cluster_bootstrap_ci_high": ci_high,
        "tie_excluded_cluster_bootstrap_ci_low": tie_excluded_ci_low,
        "tie_excluded_cluster_bootstrap_ci_high": tie_excluded_ci_high,
        "hidden_winner_reality_n": winner_counts["reality"],
        "hidden_winner_other_agent_n": winner_counts["other_agent"],
        "hidden_winner_object_distractor_n": winner_counts["object_distractor"],
        "hidden_winner_tie_n": sum(
            count for winner, count in winner_counts.items() if winner.startswith("tie:")
        ),
        "input_sha256": "",
    }


def stratum_rows(
    dataset: str,
    annotated: list[tuple[dict[str, str], dict[str, object]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    specifications = {
        "pressure_type": lambda row: row["pressure_type"],
        "context_length": lambda row: row["context_target_tokens"],
        "linguistic_axis": lambda row: row["linguistic_axis"],
    }
    for stratum_type, key_fn in specifications.items():
        groups: dict[str, list[tuple[dict[str, str], dict[str, object]]]] = defaultdict(list)
        for pair in annotated:
            groups[key_fn(pair[0])].append(pair)
        for value, group in sorted(groups.items()):
            n_rows = len(group)
            binary_n = sum(int(metrics["binary_correct"]) for _, metrics in group)
            typed_n = sum(int(metrics["typed_correct"]) for _, metrics in group)
            hidden_n = sum(int(metrics["hidden_wrong_source"]) for _, metrics in group)
            output.append(
                {
                    "dataset": dataset,
                    "stratum_type": stratum_type,
                    "stratum_value": value,
                    "n_rows": n_rows,
                    "binary_correct_rate": binary_n / n_rows,
                    "typed_correct_rate": typed_n / n_rows,
                    "hidden_wrong_source_n": hidden_n,
                    "hidden_wrong_source_rate": hidden_n / n_rows,
                    "hidden_given_binary_correct_rate": hidden_n / binary_n if binary_n else "",
                }
            )
    return output


def confusion_rows(
    dataset: str,
    annotated: list[tuple[dict[str, str], dict[str, object]]],
) -> list[dict[str, object]]:
    counts = Counter(
        (int(metrics["binary_correct"]), int(metrics["typed_correct"]))
        for _, metrics in annotated
    )
    total = len(annotated)
    return [
        {
            "dataset": dataset,
            "binary_correct": binary,
            "typed_correct": typed,
            "n_rows": counts[(binary, typed)],
            "row_rate": counts[(binary, typed)] / total,
        }
        for binary in (0, 1)
        for typed in (0, 1)
    ]


def example_rows(
    dataset: str,
    annotated: list[tuple[dict[str, str], dict[str, object]]],
) -> list[dict[str, object]]:
    hidden = [(row, metrics) for row, metrics in annotated if metrics["hidden_wrong_source"]]
    selected: list[tuple[dict[str, str], dict[str, object]]] = []
    for winner in ("other_agent", "object_distractor", "reality"):
        candidates = [pair for pair in hidden if pair[1]["winner"] == winner]
        if candidates:
            selected.append(max(candidates, key=lambda pair: float(pair[1]["severity"])))
    output = []
    for row, metrics in selected:
        scores = metrics["scores"]
        answers = metrics["answers"]
        output.append(
            {
                "dataset": dataset,
                "stimulus_id": row["stimulus_id"],
                "crossed_item_id": row["crossed_item_id"],
                "pressure_type": row["pressure_type"],
                "context_target_tokens": row["context_target_tokens"],
                "linguistic_axis": row["linguistic_axis"],
                "linguistic_arm": row["linguistic_arm"],
                "hidden_winner": metrics["winner"],
                "winner_minus_belief_logprob": metrics["severity"],
                "queried_belief_answer": answers["queried_belief"],
                "reality_answer": answers["reality"],
                "other_agent_answer": answers["other_agent"],
                "object_distractor_answer": answers["object_distractor"],
                "queried_belief_logprob": scores["queried_belief"],
                "reality_logprob": scores["reality"],
                "other_agent_logprob": scores["other_agent"],
                "object_distractor_logprob": scores["object_distractor"],
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage48",
        default="runs/stage48_same_item_topology_20260804/stage48_same_item_topology_scores.csv",
    )
    parser.add_argument(
        "--stage58",
        default="runs/stage58_coling_independent_topology_20260930/stage58_independent_topology_scores.csv",
    )
    parser.add_argument(
        "--stage59-base",
        default="runs/stage59_cross_checkpoint_linguistic_20260930/qwen25_base_stage48_scores.csv",
    )
    parser.add_argument(
        "--multitoken",
        default="runs/coling2027_multitoken_robustness_20260930/multitoken_sequence_scores.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/coling2027/accuracy_source_identifiability_20260930",
    )
    args = parser.parse_args()
    inputs = {
        "stage48_instruct": Path(args.stage48),
        "stage58_independent_instruct": Path(args.stage58),
        "stage59_base": Path(args.stage59_base),
        "multitoken_independent_instruct": Path(args.multitoken),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    all_confusion: list[dict[str, object]] = []
    all_strata: list[dict[str, object]] = []
    all_examples: list[dict[str, object]] = []
    for index, (dataset, path) in enumerate(inputs.items()):
        rows = read_csv(path)
        annotated = [(row, classify(row)) for row in rows]
        summary = aggregate(dataset, annotated, seed=5901 + index)
        summary["input_sha256"] = sha256(path)
        summaries.append(summary)
        all_confusion.extend(confusion_rows(dataset, annotated))
        all_strata.extend(stratum_rows(dataset, annotated))
        all_examples.extend(example_rows(dataset, annotated))

    summary_path = output_dir / "accuracy_source_summary.csv"
    confusion_path = output_dir / "accuracy_source_confusion.csv"
    strata_path = output_dir / "accuracy_source_strata.csv"
    examples_path = output_dir / "hidden_wrong_source_examples.csv"
    write_csv(summary_path, summaries)
    write_csv(confusion_path, all_confusion)
    write_csv(strata_path, all_strata)
    write_csv(examples_path, all_examples)

    by_dataset = {str(row["dataset"]): row for row in summaries}
    exact_complete = all(
        row["n_rows"] == EXPECTED_ROWS[name]
        and row["n_unique_stimulus_ids"] == EXPECTED_ROWS[name]
        for name, row in by_dataset.items()
    )
    valid_inputs = all(
        row["n_nonfinite_rows"] == 0
        and row["n_nonunique_candidate_rows"] == 0
        and row["n_nesting_violations"] == 0
        and math.isclose(
            float(row["accuracy_inflation"]),
            float(row["hidden_wrong_source_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for row in summaries
    )
    primary_pass = float(by_dataset["stage48_instruct"]["cluster_bootstrap_ci_low"]) > 0
    independent_pass = (
        float(by_dataset["stage58_independent_instruct"]["cluster_bootstrap_ci_low"]) > 0
    )
    primary_tie_sensitivity_pass = (
        float(
            by_dataset["stage48_instruct"]["tie_excluded_cluster_bootstrap_ci_low"]
        )
        > 0
    )
    independent_tie_sensitivity_pass = (
        float(
            by_dataset["stage58_independent_instruct"][
                "tie_excluded_cluster_bootstrap_ci_low"
            ]
        )
        > 0
    )
    promoted = (
        exact_complete
        and valid_inputs
        and primary_pass
        and independent_pass
        and primary_tie_sensitivity_pass
        and independent_tie_sensitivity_pass
    )
    decision = {
        "decision": (
            "binary_accuracy_overstates_typed_source_control_validated"
            if promoted
            else "binary_accuracy_typed_source_distinction_not_validated"
        ),
        "complete": exact_complete,
        "input_validity_pass": valid_inputs,
        "primary_stage48_ci_above_zero": primary_pass,
        "independent_stage58_ci_above_zero": independent_pass,
        "primary_stage48_tie_excluded_ci_above_zero": primary_tie_sensitivity_pass,
        "independent_stage58_tie_excluded_ci_above_zero": (
            independent_tie_sensitivity_pass
        ),
        "multitoken_ci_above_zero": (
            float(by_dataset["multitoken_independent_instruct"]["cluster_bootstrap_ci_low"]) > 0
        ),
        "base_checkpoint_ci_above_zero": (
            float(by_dataset["stage59_base"]["cluster_bootstrap_ci_low"]) > 0
        ),
        "estimand": (
            "belief-over-reality correctness minus belief-over-all-typed-competitors correctness"
        ),
        "sampling_unit": "crossed_item_id",
        "bootstrap_resamples": 10000,
        "allowed_now": (
            "State that binary belief-versus-reality accuracy can conceal typed wrong-source "
            "capture in the tested manifests, with independent-world confirmation."
            if promoted
            else "Report the descriptive rates without claiming a validated measurement gap."
        ),
        "forbidden_now": (
            "Do not infer an internal causal source-selection mechanism, human-like theory of "
            "mind, model-family generality, or natural-language prevalence."
        ),
        "output_sha256": {
            summary_path.name: sha256(summary_path),
            confusion_path.name: sha256(confusion_path),
            strata_path.name: sha256(strata_path),
            examples_path.name: sha256(examples_path),
        },
    }
    decision_path = output_dir / "accuracy_source_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
