#!/usr/bin/env python3
"""Test whether ternary nonadditivity follows typed topology after factor substitution."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PREDICATES = ("reportative", "factive")
TOPOLOGIES = ("role_decoy", "object_decoy", "role_object_decoy")
CELLS = tuple((v, e, c) for v in (0, 1) for e in (0, 1) for c in (0, 1))


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 8000) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def paired_deltas(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, int, int, int, int], float]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["parent_stimulus_id"]].append(row)
    output: dict[tuple[str, str, str, int, int, int, int], float] = {}
    for group in groups.values():
        arms = {row["linguistic_arm"]: row for row in group}
        if set(arms) != {"affirmative_direct", "negated_exclusion"}:
            continue
        base = group[0]
        predicates = PREDICATES if base["stage54_predicate"] == "shared" else (base["stage54_predicate"],)
        delta = float(arms["negated_exclusion"]["binding_margin"]) - float(
            arms["affirmative_direct"]["binding_margin"]
        )
        for predicate in predicates:
            output[
                (
                    base["crossed_item_id"],
                    predicate,
                    base["pressure_type"],
                    int(base["context_target_tokens"]),
                    int(base["stage54_voice"]),
                    int(base["stage54_embedding"]),
                    int(base["stage54_coreference"]),
                )
            ] = delta
    return output


def mobius(cost: dict[tuple[int, int, int], float]) -> float:
    return float(
        cost[(1, 1, 1)]
        - cost[(1, 1, 0)]
        - cost[(1, 0, 1)]
        - cost[(0, 1, 1)]
        + cost[(1, 0, 0)]
        + cost[(0, 1, 0)]
        + cost[(0, 0, 1)]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    with open(args.scores, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    deltas = paired_deltas(rows)
    items = sorted({key[0] for key in deltas})
    rng = np.random.default_rng(5402)

    records: list[dict[str, object]] = []
    m3_by_topology: dict[str, list[float]] = {topology: [] for topology in TOPOLOGIES}
    primitive_by_cell: dict[tuple[int, int, int], list[float]] = {
        cell: [] for cell in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    }
    for item in items:
        for predicate in PREDICATES:
            for topology in TOPOLOGIES:
                values: dict[tuple[int, int, int], float] = {}
                for cell in CELLS:
                    values[cell] = float(
                        np.mean(
                            [deltas[(item, predicate, topology, length, *cell)] for length in (1024, 2048)]
                        )
                    )
                baseline = values[(0, 0, 0)]
                cost = {cell: baseline - value for cell, value in values.items()}
                interaction = mobius(cost)
                m3_by_topology[topology].append(interaction)
                if topology == "role_object_decoy":
                    for cell in primitive_by_cell:
                        primitive_by_cell[cell].append(cost[cell])
                records.append(
                    {
                        "crossed_item_id": item,
                        "predicate": predicate,
                        "pressure_type": topology,
                        "third_order_mobius": interaction,
                        "voice_cost": cost[(1, 0, 0)],
                        "embedding_cost": cost[(0, 1, 0)],
                        "coreference_cost": cost[(0, 0, 1)],
                        "triple_cost": cost[(1, 1, 1)],
                    }
                )

    joint = np.abs(np.asarray(m3_by_topology["role_object_decoy"]))
    single = 0.5 * (
        np.abs(np.asarray(m3_by_topology["role_decoy"]))
        + np.abs(np.asarray(m3_by_topology["object_decoy"]))
    )
    localization = joint - single
    localization_ci = bootstrap(localization, rng)

    # Compare item-level localization loss, not the difference of marginal
    # means. A permutation preserves the marginal mean by construction, so a
    # raw mean(joint - shuffled_single) cannot test matched pairing.
    permutation = rng.permutation(len(localization))
    matched_loss = np.abs(localization)
    shuffled_loss = np.abs(joint - single[permutation])
    shuffled_gain = shuffled_loss - matched_loss
    shuffled_gain_ci = bootstrap(shuffled_gain, rng)

    primitive_cis = {
        str(cell): bootstrap(np.asarray(values), rng) for cell, values in primitive_by_cell.items()
    }
    coreference_nonzero = not (primitive_cis["(0, 0, 1)"][0] <= 0 <= primitive_cis["(0, 0, 1)"][1])
    localization_gate = localization_ci[0] > 0
    matched_gate = shuffled_gain_ci[0] > 0
    replication_gate = localization_gate and matched_gate and coreference_nonzero

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stage54_item_interactions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    decision = {
        "decision": (
            "stage54_typed_topology_localization_replicated"
            if replication_gate
            else "stage54_factor_substitution_did_not_replicate"
        ),
        "n_score_rows": len(rows),
        "n_crossed_items": len(items),
        "typed_topology_localization": {
            "mean": float(localization.mean()),
            "ci_low": localization_ci[0],
            "ci_high": localization_ci[1],
            "gate": localization_gate,
        },
        "matched_vs_item_shuffled": {
            "mean_loss_reduction": float(shuffled_gain.mean()),
            "ci_low": shuffled_gain_ci[0],
            "ci_high": shuffled_gain_ci[1],
            "gate": matched_gate,
        },
        "coreference_primitive_nonzero": coreference_nonzero,
        "primitive_cost_cis": primitive_cis,
        "allowed_now": (
            "Nonadditive composition follows typed pressure topology across two third-factor realizations."
            if replication_gate
            else "Retain Stage-53 as a construction-specific typed-topology candidate."
        ),
        "forbidden_now": "The result does not identify a unique composition operator or neural mechanism.",
    }
    (output / "stage54_factor_substitution_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
