#!/usr/bin/env python3
"""Preregistered, item-clustered gate for Stage-57 construction transport."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONTROLS = ("aligned", "item_shuffled", "wrong_channel", "norm_matched_random", "zero")
COMPARATORS = ("shuffled", "wrong", "random", "zero")
MIN_PASSING_LAYERS = 2


def cluster_bootstrap(values_by_item, rng, n=10000):
    items = sorted(values_by_item)
    item_means = np.asarray([np.mean(values_by_item[item]) for item in items], float)
    indices = rng.integers(0, len(items), size=(n, len(items)))
    means = item_means[indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(item_means.mean()), float(lo), float(hi), len(items)


def summarize(records, field, rng):
    values_by_item = defaultdict(list)
    for row in records:
        values_by_item[row["crossed_item_id"]].append(float(row[field]))
    mean, lo, hi, n_items = cluster_bootstrap(values_by_item, rng)
    return {
        "mean": mean,
        "ci_low": lo,
        "ci_high": hi,
        "n_independent_items": n_items,
        "n_correlated_rows": len(records),
        "gate": bool(lo > 0),
    }


def comparison_summary(records, rng):
    return {
        f"aligned_vs_{control}_error_reduction": summarize(
            records, f"aligned_vs_{control}_error_reduction", rng
        )
        for control in COMPARATORS
    }


def argmax_comparison_summary(records, rng):
    aliases = {
        "shuffled": "item_shuffled",
        "wrong": "wrong_channel",
        "random": "norm_matched_random",
        "zero": "zero",
    }
    output = {}
    for short, control in aliases.items():
        field = f"aligned_vs_{short}_argmax_gain"
        for row in records:
            row[field] = row["aligned_argmax_success"] - row[f"{control}_argmax_success"]
        output[field] = summarize(records, field, rng)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    with open(args.scores, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("empty scores")

    by_group_layer = defaultdict(dict)
    for row in rows:
        by_group_layer[(row["transport_group_id"], row["layer"])][row["control"]] = row
    complete = [
        (key, arms)
        for key, arms in by_group_layer.items()
        if set(arms) == set(CONTROLS)
    ]

    records = []
    for (group, layer), arms in complete:
        aligned = arms["aligned"]
        record = {
            "transport_group_id": group,
            "crossed_item_id": aligned["crossed_item_id"],
            "layer": int(layer),
            "pressure_type": aligned["pressure_type"],
            "predicate": aligned["predicate"],
            "length": int(aligned["length"]),
        }
        for control in CONTROLS:
            row = arms[control]
            record[f"{control}_margin_gain"] = float(row["margin_gain"])
            record[f"{control}_transport_error"] = float(row["transport_error"])
            record[f"{control}_argmax_success"] = int(row["argmax_success"])
            record[f"{control}_post_margin"] = float(row["post_margin"])
        aliases = {
            "shuffled": "item_shuffled",
            "wrong": "wrong_channel",
            "random": "norm_matched_random",
            "zero": "zero",
        }
        for short, control in aliases.items():
            record[f"aligned_vs_{short}_error_reduction"] = (
                record[f"{control}_transport_error"]
                - record["aligned_transport_error"]
            )
        records.append(record)

    rng = np.random.default_rng(5702)
    pooled = comparison_summary(records, rng)
    pooled_argmax = argmax_comparison_summary(records, rng)
    by_layer = {}
    for layer in sorted({row["layer"] for row in records}):
        layer_records = [row for row in records if row["layer"] == layer]
        comparisons = comparison_summary(layer_records, rng)
        argmax_comparisons = argmax_comparison_summary(layer_records, rng)
        by_layer[str(layer)] = {
            "comparisons": comparisons,
            "argmax_comparisons": argmax_comparisons,
            "response_reconstruction_gate": all(x["gate"] for x in comparisons.values()),
            "typed_controller_gate": all(x["gate"] for x in argmax_comparisons.values()),
        }

    passing_layers = [
        int(layer)
        for layer, result in by_layer.items()
        if result["response_reconstruction_gate"]
    ]
    controller_passing_layers = [
        int(layer)
        for layer, result in by_layer.items()
        if result["response_reconstruction_gate"] and result["typed_controller_gate"]
    ]
    pooled_gate = all(result["gate"] for result in pooled.values())
    pooled_controller_gate = all(result["gate"] for result in pooled_argmax.values())
    layer_gate = len(passing_layers) >= MIN_PASSING_LAYERS
    controller_layer_gate = len(controller_passing_layers) >= MIN_PASSING_LAYERS
    coverage_gate = (
        len(complete) == 288 * 3
        and len({row["crossed_item_id"] for row in records}) == 24
    )
    response_reconstruction = pooled_gate and layer_gate and coverage_gate
    typed_controller_promotion = (
        response_reconstruction and pooled_controller_gate and controller_layer_gate
    )

    aligned_success = np.asarray([row["aligned_argmax_success"] for row in records])
    success = {}
    for control in CONTROLS[1:]:
        control_success = np.asarray([row[f"{control}_argmax_success"] for row in records])
        success[control] = {
            "aligned_rate": float(aligned_success.mean()),
            "control_rate": float(control_success.mean()),
            "aligned_minus_control": float(aligned_success.mean() - control_success.mean()),
        }

    decision = {
        "decision": (
            "stage57_typed_controller_transport_gate_passed"
            if typed_controller_promotion
            else (
                "stage57_response_reconstruction_only_typed_controller_failed"
                if response_reconstruction
                else "stage57_construction_transport_gate_failed"
            )
        ),
        "n_score_rows": len(rows),
        "n_complete_group_layers": len(complete),
        "n_independent_items": len({row["crossed_item_id"] for row in records}),
        "coverage_gate": coverage_gate,
        "pooled_item_clustered_error_reduction": pooled,
        "pooled_item_clustered_argmax_gain": pooled_argmax,
        "layerwise_item_clustered_error_reduction": by_layer,
        "passing_layers": passing_layers,
        "controller_passing_layers": controller_passing_layers,
        "minimum_passing_layers": MIN_PASSING_LAYERS,
        "pooled_gate": pooled_gate,
        "pooled_controller_gate": pooled_controller_gate,
        "layer_gate": layer_gate,
        "controller_layer_gate": controller_layer_gate,
        "response_reconstruction_gate": response_reconstruction,
        "typed_controller_transport_gate": typed_controller_promotion,
        "argmax_success_descriptive": success,
        "promotion_rule": (
            "Response reconstruction requires aligned transport to reduce source-response "
            "error against all four controls under item-clustered bootstrap at two or more "
            "layers. Typed-controller promotion additionally requires aligned transport to "
            "improve intended-channel argmax success against all controls, pooled and at two "
            "or more layers."
        ),
        "allowed_now": (
            "Claim directional construction-specific typed-controller transport."
            if typed_controller_promotion
            else (
                "Claim only that same-item aligned activation deltas reconstruct the source "
                "construction response better than shuffled, wrong-channel, random, and zero "
                "controls; typed controller transport is not supported."
                if response_reconstruction
                else "No construction transport claim is supported."
            )
        ),
        "forbidden_now": (
            "Do not equate response reconstruction with intended-source control; do not claim "
            "global belief control, construction-general transport, a unique composition "
            "operator, or a unique neural implementation."
        ),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if records:
        with (output_dir / "stage57_transport_group_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (output_dir / "stage57_transport_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
