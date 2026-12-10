#!/usr/bin/env python3
"""Test frozen accessibility-cost predictions on unseen compound constructions."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ACTIVE_ANALOGUES = {
    "passive_global_reportative": "global_reportative",
    "passive_local_reportative": "local_reportative",
    "passive_global_factive": "global_factive",
    "passive_local_factive": "local_factive",
}


def read_rows(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def topology_effects(rows: list[dict[str, str]], form_field: str) -> dict[tuple[str, str], float]:
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    deltas: dict[tuple[str, str, int, str], float] = {}
    for group in parents.values():
        arms = {row["linguistic_arm"]: row for row in group}
        base = group[0]
        deltas[(base["crossed_item_id"], base[form_field], int(base["context_target_tokens"]), base["pressure_type"])] = (
            float(arms["negated_exclusion"]["binding_margin"])
            - float(arms["affirmative_direct"]["binding_margin"])
        )
    result: dict[tuple[str, str], float] = {}
    for item, form, _, _ in deltas:
        if (item, form) in result:
            continue
        values = []
        for length in (1024, 2048):
            role = deltas[(item, form, length, "role_decoy")]
            obj = deltas[(item, form, length, "object_decoy")]
            joint = deltas[(item, form, length, "role_object_decoy")]
            values.append(joint - 0.5 * (role + obj))
        result[(item, form)] = float(np.mean(values))
    return result


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n: int = 10000) -> tuple[float, float]:
    sampled = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage50-scores", required=True)
    parser.add_argument("--stage51-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    train = topology_effects(read_rows(args.stage50_scores), "stage50_story_form")
    test_rows = read_rows(args.stage51_scores)
    test = topology_effects(test_rows, "stage51_story_form")
    items = sorted({item for item, _ in test})
    voice_cost = {
        item: train[(item, "passive_unembedded")] - train[(item, "active_unembedded")]
        for item in items
    }

    records: list[dict[str, object]] = []
    pooled_gain = []
    cell_residual_passes = 0
    sign_passes = 0
    rng = np.random.default_rng(5101)
    for passive_form, active_form in ACTIVE_ANALOGUES.items():
        actual = np.asarray([test[(item, passive_form)] for item in items])
        predicted = []
        no_voice = []
        for item in items:
            other_costs = [voice_cost[other] for other in items if other != item]
            loo_voice = float(np.mean(other_costs or list(voice_cost.values())))
            active_value = train[(item, active_form)]
            predicted.append(active_value + loo_voice)
            no_voice.append(active_value)
        predicted_arr = np.asarray(predicted)
        no_voice_arr = np.asarray(no_voice)
        residual = actual - predicted_arr
        residual_low, residual_high = bootstrap_mean(residual, rng)
        residual_pass = residual_low <= 0 <= residual_high
        cell_residual_passes += int(residual_pass)
        sign_pass = np.sign(actual.mean()) == np.sign(predicted_arr.mean())
        sign_passes += int(sign_pass)
        gain = np.abs(actual - no_voice_arr) - np.abs(actual - predicted_arr)
        pooled_gain.extend(gain.tolist())
        records.append({
            "held_out_form": passive_form,
            "n_items": len(items),
            "actual_mean": float(actual.mean()),
            "predicted_mean": float(predicted_arr.mean()),
            "no_voice_mean": float(no_voice_arr.mean()),
            "mean_residual": float(residual.mean()),
            "residual_ci_low": residual_low,
            "residual_ci_high": residual_high,
            "residual_ci_contains_zero": int(residual_pass),
            "predicted_sign_matches": int(sign_pass),
            "prediction_mae": float(np.abs(actual - predicted_arr).mean()),
            "no_voice_mae": float(np.abs(actual - no_voice_arr).mean()),
        })

    gain_arr = np.asarray(pooled_gain)
    gain_low, gain_high = bootstrap_mean(gain_arr, rng)
    gates = {
        "prediction_beats_no_voice": gain_low > 0,
        "cell_residual_coverage": cell_residual_passes >= 3,
        "cell_sign_prediction": sign_passes >= 3,
    }
    promoted = all(gates.values())
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stage51_accessibility_budget_prediction_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    decision = {
        "decision": "stage51_accessibility_budget_predictive_composition_validated" if promoted else "stage51_accessibility_budget_predictive_composition_not_validated",
        "n_score_rows": len(test_rows),
        "n_crossed_items": len(items),
        "n_held_out_compound_forms": len(ACTIVE_ANALOGUES),
        "gates": gates,
        "prediction_gain_over_no_voice": {
            "mean": float(gain_arr.mean()),
            "ci_low": gain_low,
            "ci_high": gain_high,
        },
        "allowed_now": (
            "Claim that a frozen voice accessibility cost predicts unseen passive-by-embedding topology responses."
            if promoted
            else "Use the residual pattern to identify non-additive construction interactions; do not claim compositional accessibility costs."
        ),
        "forbidden_now": "Predictive behavioral composition does not establish a hidden-state additive circuit or unrestricted linguistic generality.",
    }
    (output / "stage51_accessibility_budget_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
