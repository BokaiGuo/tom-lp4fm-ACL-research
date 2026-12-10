#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


def _read_effects(run_dirs: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for run_dir in run_dirs:
        path = Path(run_dir) / "stage36_typed_contrast_effects.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_stat(
    item_ids: list[str],
    statistic: Callable[[list[str]], float],
    *,
    seed: int,
    draws: int,
) -> tuple[float, float, float]:
    observed = statistic(item_ids)
    rng = random.Random(seed)
    samples = [
        statistic([item_ids[rng.randrange(len(item_ids))] for _ in item_ids])
        for _ in range(draws)
    ]
    return observed, _percentile(samples, 0.025), _percentile(samples, 0.975)


def _target_logit(row: dict[str, str]) -> float:
    return float(row[f"delta_{row['target_channel']}_logprob"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Item-paired bootstrap validation for Stage-36 typed contrast mechanism."
    )
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--low-alpha", type=float, default=1.0)
    parser.add_argument("--high-alpha", type=float, default=2.0)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--min-dose-logit-gain", type=float, default=0.2)
    parser.add_argument("--min-mechanism-effect", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_effects(args.run_dirs)
    indexed: dict[
        tuple[str, str, str, str, float, str, str, str], dict[str, str]
    ] = {}
    named_items: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        named = (
            row["stage34_transport_direction"],
            row["candidate_cell_id"],
            row["layer"],
        )
        item_id = row["item_id"]
        named_items[named].add(item_id)
        indexed[
            named
            + (
                item_id,
                float(row["stage36_alpha"]),
                row["stage36_delta_source"],
                row["stage36_contrast_source"],
                row["stage36_channel_role"],
            )
        ] = row

    specificity_rows: list[dict[str, Any]] = []
    dose_rows: list[dict[str, Any]] = []
    mechanism_rows: list[dict[str, Any]] = []
    named_robust_specificity: dict[tuple[str, str, str], int] = {}
    named_robust_dose: dict[tuple[str, str, str], int] = {}

    for named_index, (named, item_set) in enumerate(sorted(named_items.items())):
        item_ids = sorted(item_set)
        selective_passes = 0
        dose_passes = 0
        for delta_source in ("target_checkpoint", "source_checkpoint"):
            for contrast_source in ("target_checkpoint", "source_checkpoint"):
                def specificity_values(sampled: list[str], field: str) -> float:
                    differences = []
                    for item_id in sampled:
                        target = indexed[
                            named
                            + (
                                item_id,
                                args.high_alpha,
                                delta_source,
                                contrast_source,
                                "target",
                            )
                        ]
                        wrong = indexed[
                            named
                            + (
                                item_id,
                                args.high_alpha,
                                delta_source,
                                contrast_source,
                                "wrong",
                            )
                        ]
                        random_control = indexed[
                            named
                            + (
                                item_id,
                                args.high_alpha,
                                delta_source,
                                "random",
                                "random",
                            )
                        ]
                        differences.append(
                            float(target[field])
                            - max(float(wrong[field]), float(random_control[field]))
                        )
                    return sum(differences) / len(differences)

                budget = _bootstrap_stat(
                    item_ids,
                    lambda sampled: specificity_values(sampled, "signed_budget_effect"),
                    seed=args.seed + named_index * 100 + len(specificity_rows),
                    draws=args.draws,
                )
                argmax = _bootstrap_stat(
                    item_ids,
                    lambda sampled: specificity_values(sampled, "expected_argmax_success"),
                    seed=args.seed + 10_000 + named_index * 100 + len(specificity_rows),
                    draws=args.draws,
                )
                specificity_gate = int(budget[1] > 0.0 and argmax[1] > 0.0)
                selective_passes += specificity_gate
                specificity_rows.append(
                    {
                        "transport_direction": named[0],
                        "candidate_cell_id": named[1],
                        "layer": named[2],
                        "delta_source": delta_source,
                        "contrast_source": contrast_source,
                        "n_items": len(item_ids),
                        "mean_target_minus_max_control_budget": budget[0],
                        "budget_p025": budget[1],
                        "budget_p975": budget[2],
                        "mean_target_minus_max_control_argmax": argmax[0],
                        "argmax_p025": argmax[1],
                        "argmax_p975": argmax[2],
                        "paired_specificity_gate": specificity_gate,
                    }
                )

                def dose_stat(sampled: list[str]) -> float:
                    differences = []
                    for item_id in sampled:
                        high = indexed[
                            named
                            + (
                                item_id,
                                args.high_alpha,
                                delta_source,
                                contrast_source,
                                "target",
                            )
                        ]
                        low = indexed[
                            named
                            + (
                                item_id,
                                args.low_alpha,
                                delta_source,
                                contrast_source,
                                "target",
                            )
                        ]
                        differences.append(_target_logit(high) - _target_logit(low))
                    return sum(differences) / len(differences)

                dose = _bootstrap_stat(
                    item_ids,
                    dose_stat,
                    seed=args.seed + 20_000 + named_index * 100 + len(dose_rows),
                    draws=args.draws,
                )
                dose_gate = int(dose[1] >= args.min_dose_logit_gain)
                dose_passes += dose_gate
                dose_rows.append(
                    {
                        "transport_direction": named[0],
                        "candidate_cell_id": named[1],
                        "layer": named[2],
                        "delta_source": delta_source,
                        "contrast_source": contrast_source,
                        "n_items": len(item_ids),
                        "mean_high_minus_low_target_logit": dose[0],
                        "dose_p025": dose[1],
                        "dose_p975": dose[2],
                        "robust_dose_gate": dose_gate,
                    }
                )

        named_robust_specificity[named] = int(selective_passes > 0)
        named_robust_dose[named] = int(dose_passes > 0)

        def factorial_effects(sampled: list[str]) -> tuple[float, float, float]:
            values: dict[tuple[str, str], list[float]] = defaultdict(list)
            for item_id in sampled:
                for delta_source in ("target_checkpoint", "source_checkpoint"):
                    for contrast_source in ("target_checkpoint", "source_checkpoint"):
                        row = indexed[
                            named
                            + (
                                item_id,
                                args.high_alpha,
                                delta_source,
                                contrast_source,
                                "target",
                            )
                        ]
                        values[(delta_source, contrast_source)].append(_target_logit(row))
            means = {key: sum(group) / len(group) for key, group in values.items()}
            y00 = means[("target_checkpoint", "target_checkpoint")]
            y01 = means[("target_checkpoint", "source_checkpoint")]
            y10 = means[("source_checkpoint", "target_checkpoint")]
            y11 = means[("source_checkpoint", "source_checkpoint")]
            return (
                ((y10 + y11) - (y00 + y01)) / 2.0,
                ((y01 + y11) - (y00 + y10)) / 2.0,
                y11 - y10 - y01 + y00,
            )

        observed_effects = factorial_effects(item_ids)
        rng = random.Random(args.seed + 30_000 + named_index)
        bootstrap_effects = [
            factorial_effects(
                [item_ids[rng.randrange(len(item_ids))] for _ in item_ids]
            )
            for _ in range(args.draws)
        ]
        dominance = [
            abs(effect[0]) - max(abs(effect[1]), abs(effect[2]))
            for effect in bootstrap_effects
        ]
        dominance_observed = abs(observed_effects[0]) - max(
            abs(observed_effects[1]), abs(observed_effects[2])
        )
        dominance_p025 = _percentile(dominance, 0.025)
        mechanism_rows.append(
            {
                "transport_direction": named[0],
                "candidate_cell_id": named[1],
                "layer": named[2],
                "n_items": len(item_ids),
                "delta_source_main_target_logit": observed_effects[0],
                "contrast_source_main_target_logit": observed_effects[1],
                "interaction_target_logit": observed_effects[2],
                "trajectory_dominance_margin": dominance_observed,
                "trajectory_dominance_p025": dominance_p025,
                "trajectory_dominance_p975": _percentile(dominance, 0.975),
                "robust_specificity_gate": named_robust_specificity[named],
                "robust_dose_gate": named_robust_dose[named],
                "robust_trajectory_class_gate": int(
                    abs(observed_effects[0]) >= args.min_mechanism_effect
                    and dominance_p025 > 0.0
                ),
            }
        )

    robust_rows = [
        row
        for row in mechanism_rows
        if row["robust_specificity_gate"]
        and row["robust_dose_gate"]
        and row["robust_trajectory_class_gate"]
    ]
    decision = {
        "decision": (
            "stage36_activation_trajectory_rewiring_bootstrap_validated"
            if len(robust_rows) == len(mechanism_rows) and mechanism_rows
            else "stage36_typed_contrast_valid_but_mechanism_class_not_uniformly_bootstrap_separated"
        ),
        "readiness": "validated_real_item_paired_bootstrap",
        "n_named_rows": len(mechanism_rows),
        "n_bootstrap_robust_trajectory_rows": len(robust_rows),
        "n_specificity_tests": len(specificity_rows),
        "n_specificity_tests_passed": sum(
            row["paired_specificity_gate"] for row in specificity_rows
        ),
        "n_dose_tests": len(dose_rows),
        "n_dose_tests_passed": sum(row["robust_dose_gate"] for row in dose_rows),
        "allowed_now": (
            "Report activation-trajectory rewiring as the bootstrap-stable dominant Stage-36 mechanism class for all named rows."
            if len(robust_rows) == len(mechanism_rows) and mechanism_rows
            else "Report typed contrast selectivity and dose response, but keep activation-trajectory rewiring as a candidate class where dominance is not bootstrap-separated."
        ),
        "forbidden_now": "Do not generalize beyond the named Qwen2.5-7B Base/Instruct rows or equate answer-channel rewiring with a complete internal belief controller.",
    }
    _write_csv(output_dir / "stage36_specificity_bootstrap.csv", specificity_rows)
    _write_csv(output_dir / "stage36_dose_bootstrap.csv", dose_rows)
    _write_csv(output_dir / "stage36_mechanism_bootstrap.csv", mechanism_rows)
    (output_dir / "stage36_bootstrap_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    report = (
        "# Stage-36 item-paired bootstrap validation\n\n"
        f"- Decision: `{decision['decision']}`\n"
        f"- Robust trajectory rows: `{len(robust_rows)}/{len(mechanism_rows)}`\n"
        f"- Specificity tests passed: `{decision['n_specificity_tests_passed']}/{decision['n_specificity_tests']}`\n"
        f"- Dose tests passed: `{decision['n_dose_tests_passed']}/{decision['n_dose_tests']}`\n\n"
        f"{decision['allowed_now']}\n\n{decision['forbidden_now']}\n"
    )
    (output_dir / "stage36_bootstrap_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
