#!/usr/bin/env python3
"""Audit ternary composition with parameter-free operator predictions."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PREDICATES = ("reportative", "factive")
TOPOLOGIES = ("role_decoy", "object_decoy", "role_object_decoy")
CELLS = tuple((v, e, o) for v in (0, 1) for e in (0, 1) for o in (0, 1))
CANDIDATES = ("additive", "max_shared_access", "average_compression", "pairwise_only")


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 8000) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def linguistic_deltas(rows: list[dict[str, str]]) -> dict[tuple[str, str, int, int, int, int, str], float]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["parent_stimulus_id"]].append(row)
    deltas: dict[tuple[str, str, int, int, int, int, str], float] = {}
    for group in groups.values():
        by_arm = {row["linguistic_arm"]: row for row in group}
        if set(by_arm) != {"affirmative_direct", "negated_exclusion"}:
            continue
        base = group[0]
        predicates = PREDICATES if base["stage53_predicate"] == "shared" else (base["stage53_predicate"],)
        value = float(by_arm["negated_exclusion"]["binding_margin"]) - float(
            by_arm["affirmative_direct"]["binding_margin"]
        )
        for predicate in predicates:
            key = (
                base["crossed_item_id"],
                predicate,
                int(base["stage53_voice"]),
                int(base["stage53_embedding"]),
                int(base["stage53_order"]),
                int(base["context_target_tokens"]),
                base["pressure_type"],
            )
            deltas[key] = value
    return deltas


def effects_from_deltas(
    deltas: dict[tuple[str, str, int, int, int, int, str], float]
) -> tuple[dict[tuple[str, str, int, int, int], float], dict[tuple[str, str, str, int, int, int], float]]:
    items = sorted({key[0] for key in deltas})
    gamma: dict[tuple[str, str, int, int, int], float] = {}
    raw: dict[tuple[str, str, str, int, int, int], float] = {}
    for item in items:
        for predicate in PREDICATES:
            for cell in CELLS:
                per_length = []
                per_topology: dict[str, list[float]] = {topology: [] for topology in TOPOLOGIES}
                for length in (1024, 2048):
                    values = {
                        topology: deltas[(item, predicate, *cell, length, topology)]
                        for topology in TOPOLOGIES
                    }
                    per_length.append(
                        values["role_object_decoy"]
                        - 0.5 * (values["role_decoy"] + values["object_decoy"])
                    )
                    for topology, value in values.items():
                        per_topology[topology].append(value)
                gamma[(item, predicate, *cell)] = float(np.mean(per_length))
                for topology, values in per_topology.items():
                    raw[(item, predicate, topology, *cell)] = float(np.mean(values))
    return gamma, raw


def costs(values: dict[tuple[int, int, int], float]) -> dict[tuple[int, int, int], float]:
    baseline = values[(0, 0, 0)]
    return {cell: baseline - value for cell, value in values.items()}


def predictions(cost: dict[tuple[int, int, int], float]) -> dict[str, float]:
    singles = [cost[(1, 0, 0)], cost[(0, 1, 0)], cost[(0, 0, 1)]]
    return {
        "additive": float(sum(singles)),
        "max_shared_access": float(max(singles)),
        "average_compression": float(np.mean(singles)),
        "pairwise_only": float(
            cost[(1, 1, 0)]
            + cost[(1, 0, 1)]
            + cost[(0, 1, 1)]
            - sum(singles)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    with open(args.scores, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    deltas = linguistic_deltas(rows)
    gamma, raw = effects_from_deltas(deltas)
    items = sorted({key[0] for key in gamma})
    rng = np.random.default_rng(5302)

    item_records: list[dict[str, object]] = []
    errors: dict[str, list[float]] = {candidate: [] for candidate in CANDIDATES}
    shuffled_errors: dict[str, list[float]] = {candidate: [] for candidate in CANDIDATES}
    wrong_errors: dict[str, list[float]] = {candidate: [] for candidate in CANDIDATES}
    predictions_by_predicate: dict[str, dict[str, list[float]]] = {
        predicate: {candidate: [] for candidate in CANDIDATES} for predicate in PREDICATES
    }
    actual_by_predicate: dict[str, list[float]] = {predicate: [] for predicate in PREDICATES}
    cost_by_item_predicate: dict[tuple[str, str], dict[tuple[int, int, int], float]] = {}

    for predicate in PREDICATES:
        for item in items:
            values = {cell: gamma[(item, predicate, *cell)] for cell in CELLS}
            item_cost = costs(values)
            cost_by_item_predicate[(item, predicate)] = item_cost
            pred = predictions(item_cost)
            actual = item_cost[(1, 1, 1)]
            actual_by_predicate[predicate].append(actual)
            for candidate in CANDIDATES:
                predictions_by_predicate[predicate][candidate].append(pred[candidate])
                errors[candidate].append(abs(actual - pred[candidate]))
            m3 = (
                actual
                - item_cost[(1, 1, 0)]
                - item_cost[(1, 0, 1)]
                - item_cost[(0, 1, 1)]
                + item_cost[(1, 0, 0)]
                + item_cost[(0, 1, 0)]
                + item_cost[(0, 0, 1)]
            )
            item_records.append(
                {
                    "crossed_item_id": item,
                    "predicate": predicate,
                    "actual_triple_cost": actual,
                    "third_order_mobius": m3,
                    **{f"prediction_{name}": value for name, value in pred.items()},
                    **{f"abs_error_{name}": abs(actual - value) for name, value in pred.items()},
                }
            )

    for predicate in PREDICATES:
        other = "factive" if predicate == "reportative" else "reportative"
        permutation = rng.permutation(len(items))
        actual = np.asarray(actual_by_predicate[predicate])
        for candidate in CANDIDATES:
            matched = np.asarray(predictions_by_predicate[predicate][candidate])
            shuffled = matched[permutation]
            wrong = np.asarray(predictions_by_predicate[other][candidate])
            shuffled_errors[candidate].extend(np.abs(actual - shuffled).tolist())
            wrong_errors[candidate].extend(np.abs(actual - wrong).tolist())

    candidate_records: list[dict[str, object]] = []
    mean_errors = {candidate: float(np.mean(errors[candidate])) for candidate in CANDIDATES}
    winner = min(CANDIDATES, key=mean_errors.get)
    decisive_against_all = True
    for candidate in CANDIDATES:
        own = np.asarray(errors[candidate])
        own_ci = bootstrap(own, rng)
        competitor_gains = []
        for other in CANDIDATES:
            if other == candidate:
                continue
            gain = np.asarray(errors[other]) - own
            competitor_gains.append(bootstrap(gain, rng)[0])
        shuffled_gain = np.asarray(shuffled_errors[candidate]) - own
        wrong_gain = np.asarray(wrong_errors[candidate]) - own
        shuffled_ci = bootstrap(shuffled_gain, rng)
        wrong_ci = bootstrap(wrong_gain, rng)
        decisive = (
            candidate == winner
            and min(competitor_gains) > 0
            and shuffled_ci[0] > 0
            and wrong_ci[0] > 0
        )
        if candidate == winner:
            decisive_against_all = decisive
        candidate_records.append(
            {
                "candidate_operator": candidate,
                "mean_absolute_error": float(own.mean()),
                "mae_ci_low": own_ci[0],
                "mae_ci_high": own_ci[1],
                "min_gain_over_other_operator_ci_low": float(min(competitor_gains)),
                "matched_vs_item_shuffled_gain": float(shuffled_gain.mean()),
                "matched_vs_item_shuffled_ci_low": shuffled_ci[0],
                "matched_vs_item_shuffled_ci_high": shuffled_ci[1],
                "matched_vs_wrong_predicate_gain": float(wrong_gain.mean()),
                "matched_vs_wrong_predicate_ci_low": wrong_ci[0],
                "matched_vs_wrong_predicate_ci_high": wrong_ci[1],
                "decisive_operator_gate": int(decisive),
            }
        )

    topology_m3: dict[str, list[float]] = {topology: [] for topology in TOPOLOGIES}
    for predicate in PREDICATES:
        for item in items:
            for topology in TOPOLOGIES:
                values = {cell: raw[(item, predicate, topology, *cell)] for cell in CELLS}
                c = costs(values)
                topology_m3[topology].append(
                    c[(1, 1, 1)]
                    - c[(1, 1, 0)]
                    - c[(1, 0, 1)]
                    - c[(0, 1, 1)]
                    + c[(1, 0, 0)]
                    + c[(0, 1, 0)]
                    + c[(0, 0, 1)]
                )
    localization = np.abs(np.asarray(topology_m3["role_object_decoy"])) - 0.5 * (
        np.abs(np.asarray(topology_m3["role_decoy"]))
        + np.abs(np.asarray(topology_m3["object_decoy"]))
    )
    localization_ci = bootstrap(localization, rng)
    typed_competition_gate = localization_ci[0] > 0 and not decisive_against_all

    primitive_arrays = {cell: [] for cell in ((1, 0, 0), (0, 1, 0), (0, 0, 1))}
    for c in cost_by_item_predicate.values():
        for cell in primitive_arrays:
            primitive_arrays[cell].append(c[cell])
    primitive_cis = {str(cell): bootstrap(np.asarray(values), rng) for cell, values in primitive_arrays.items()}
    monotone_access_gate = all(low > 0 for low, _ in primitive_cis.values())

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stage53_operator_candidates.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidate_records[0]))
        writer.writeheader()
        writer.writerows(candidate_records)
    with (output / "stage53_item_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(item_records[0]))
        writer.writeheader()
        writer.writerows(item_records)

    if decisive_against_all and monotone_access_gate:
        classification = winner
    elif typed_competition_gate:
        classification = "typed_topology_localization"
    else:
        classification = "operator_not_identified"
    decision = {
        "decision": (
            "stage53_operator_class_identified"
            if decisive_against_all and monotone_access_gate
            else "stage53_typed_topology_localized"
            if typed_competition_gate
            else "stage53_operator_not_identified"
        ),
        "classification": classification,
        "n_score_rows": len(rows),
        "n_crossed_items": len(items),
        "winner_by_mean_mae": winner,
        "winner_decisive_gate": decisive_against_all,
        "typed_competition_localization": {
            "mean": float(localization.mean()),
            "ci_low": localization_ci[0],
            "ci_high": localization_ci[1],
            "gate": typed_competition_gate,
        },
        "monotone_access_eligibility": {
            "gate": monotone_access_gate,
            "primitive_cost_cis": primitive_cis,
        },
        "allowed_now": (
            "Name the winning behavioral operator class under frozen controls."
            if decisive_against_all and monotone_access_gate
            else "Report topology-localized third-order nonadditivity as a typed-competition candidate."
            if typed_competition_gate
            else "Retain mechanism non-identifiability and report the ternary falsification boundary."
        ),
        "forbidden_now": (
            "Topology localization does not identify a unique composition operator or neural implementation."
        ),
    }
    (output / "stage53_operator_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
