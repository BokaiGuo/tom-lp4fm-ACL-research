#!/usr/bin/env python3
"""Hierarchical decomposition of Stage-53/54 topology interactions.

This is a descriptive random-intercept audit, not a hidden-state causal test.
The inference unit remains the crossed latent item; predicates and topologies
are repeated observations within item and stage.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.build_stage53_operator_discrimination_gate import effects_from_deltas, linguistic_deltas

STAGES = ("stage53_clause_order", "stage54_coreference")
TOPOLOGIES = ("role_decoy", "object_decoy", "role_object_decoy")
PREDICATES = ("reportative", "factive")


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


def read_csv(path: str, stage: str) -> list[dict[str, object]]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output: list[dict[str, object]] = []
    if stage == STAGES[0]:
        # Stage-53's item prediction audit intentionally stores only the
        # aggregate M123. Reconstruct topology-specific M123 from the frozen
        # raw score file before entering the hierarchical decomposition.
        deltas = linguistic_deltas(rows)
        _, raw = effects_from_deltas(deltas)
        items = sorted({key[0] for key in raw})
        for item in items:
            for predicate in PREDICATES:
                for topology in TOPOLOGIES:
                    values = {
                        cell: float(np.mean([raw[(item, predicate, topology, *cell)] for _ in (0,)]))
                        for cell in ((v, e, o) for v in (0, 1) for e in (0, 1) for o in (0, 1))
                    }
                    baseline = values[(0, 0, 0)]
                    values = {cell: baseline - value for cell, value in values.items()}
                    output.append(
                        {
                            "stage": stage,
                            "item": item,
                            "predicate": predicate,
                            "topology": topology,
                            "m3": mobius(values),
                        }
                    )
        return output
    for row in rows:
        output.append(
            {
                "stage": stage,
                "item": row["crossed_item_id"],
                "predicate": row["predicate"],
                "topology": row["pressure_type"],
                "m3": float(row["third_order_mobius"]),
            }
        )
    return output


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 8000) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def mean_ci(values: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    low, high = bootstrap(values, rng)
    return {"mean": float(values.mean()), "ci_low": low, "ci_high": high}


def item_matrix(rows: list[dict[str, object]], stage: str, topology: str) -> dict[str, float]:
    selected = [r for r in rows if r["stage"] == stage and r["topology"] == topology]
    by_item: dict[str, list[float]] = {}
    for row in selected:
        key = f"{row['item']}::{row['predicate']}"
        by_item.setdefault(key, []).append(float(row["m3"]))
    return {key: float(np.mean(values)) for key, values in by_item.items()}


def random_intercept_decomposition(values: dict[str, float]) -> dict[str, float]:
    arr = np.asarray(list(values.values()), dtype=float)
    grand = float(arr.mean())
    by_item: dict[str, list[float]] = {}
    for key, value in values.items():
        item = key.split("::", 1)[0]
        by_item.setdefault(item, []).append(value)
    item_means = np.asarray([np.mean(v) for v in by_item.values()], dtype=float)
    item_variance = float(item_means.var(ddof=1)) if len(item_means) > 1 else 0.0
    residuals = np.asarray(
        [value - np.mean(by_item[key.split("::", 1)[0]]) for key, value in values.items()],
        dtype=float,
    )
    residual_variance = float(residuals.var(ddof=1)) if len(residuals) > 1 else 0.0
    return {
        "grand_mean": grand,
        "item_variance": item_variance,
        "residual_variance": residual_variance,
        "item_sd": float(np.sqrt(item_variance)),
        "n_items": int(len(by_item)),
        "n_item_predicate_observations": int(len(arr)),
    }


def corr(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return float("nan")
    x = np.asarray([a[k] for k in keys])
    y = np.asarray([b[k] for k in keys])
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage53", required=True)
    parser.add_argument("--stage54", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    rows = read_csv(args.stage53, STAGES[0]) + read_csv(args.stage54, STAGES[1])
    items = sorted({str(r["item"]) for r in rows})
    rng = np.random.default_rng(5501)

    topology_records: list[dict[str, object]] = []
    matrices: dict[tuple[str, str], dict[str, float]] = {}
    for stage in STAGES:
        for topology in TOPOLOGIES:
            matrix = item_matrix(rows, stage, topology)
            matrices[(stage, topology)] = matrix
            summary = random_intercept_decomposition(matrix)
            summary.update({"stage": stage, "topology": topology})
            summary.update(mean_ci(np.asarray(list(matrix.values())), rng))
            topology_records.append(summary)

    specificity_records: list[dict[str, object]] = []
    for stage in STAGES:
        joint = matrices[(stage, "role_object_decoy")]
        role = matrices[(stage, "role_decoy")]
        obj = matrices[(stage, "object_decoy")]
        specificity = {
            key: abs(joint[key]) - 0.5 * (abs(role[key]) + abs(obj[key]))
            for key in sorted(set(joint) & set(role) & set(obj))
        }
        rec = {
            "stage": stage,
            "n_items": len({key.split("::", 1)[0] for key in specificity}),
            "n_item_predicate_observations": len(specificity),
        }
        rec.update(mean_ci(np.asarray(list(specificity.values())), rng))
        rec.update(random_intercept_decomposition(specificity))
        specificity_records.append(rec)

    cross_stage_records: list[dict[str, object]] = []
    for topology in TOPOLOGIES:
        a = matrices[(STAGES[0], topology)]
        b = matrices[(STAGES[1], topology)]
        keys = sorted(set(a) & set(b))
        delta = np.asarray([b[k] - a[k] for k in keys])
        cross_stage_records.append(
            {
                "topology": topology,
                "n_items": len(keys),
                "stage54_minus_stage53": float(delta.mean()),
                "delta_ci_low": bootstrap(delta, rng)[0],
                "delta_ci_high": bootstrap(delta, rng)[1],
                "item_correlation": corr(a, b),
                "stage53_item_variance": float(np.var([a[k] for k in keys], ddof=1)),
                "stage54_item_variance": float(np.var([b[k] for k in keys], ddof=1)),
            }
        )

    # The key diagnostic is whether Stage-54 retains a pooled contrast but loses
    # item-level alignment with Stage-53. This is descriptive evidence, not a
    # claim that the two linguistic factors instantiate the same latent cause.
    joint_corr = next(r["item_correlation"] for r in cross_stage_records if r["topology"] == "role_object_decoy")
    s53 = next(r for r in specificity_records if r["stage"] == STAGES[0])
    s54 = next(r for r in specificity_records if r["stage"] == STAGES[1])
    decision = {
        "decision": "stage55_hierarchical_audit_complete",
        "n_rows": len(rows),
        "n_items": len(items),
        "model_description": "stage/topology fixed summaries with item-level random-intercept variance and paired cross-stage contrasts",
        "pooled_topology_effect": "reported as item-cluster means; no causal or neural interpretation",
        "specificity": specificity_records,
        "cross_stage": cross_stage_records,
        "interpretation": (
            "pooled_effect_with_low_item_alignment"
            if s54["mean"] > 0 and float(joint_corr) < 0.3
            else "stable_item_alignment"
            if float(joint_corr) >= 0.3
            else "pooled_effect_not_retained"
        ),
        "allowed_now": "Describe Stage-54 as a specificity boundary; use the joint effect as a pooled behavioral signal only.",
        "forbidden_now": "A hierarchical behavioral decomposition does not identify a shared latent mechanism or composition operator.",
    }

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stage55_topology_random_intercept.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(topology_records[0]))
        writer.writeheader(); writer.writerows(topology_records)
    with (output / "stage55_specificity.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(specificity_records[0]))
        writer.writeheader(); writer.writerows(specificity_records)
    with (output / "stage55_cross_stage.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cross_stage_records[0]))
        writer.writeheader(); writer.writerows(cross_stage_records)
    (output / "stage55_hierarchical_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
