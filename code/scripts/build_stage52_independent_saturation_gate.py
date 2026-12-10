#!/usr/bin/env python3
"""Confirm subadditive accessibility saturation on independent latent items."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 10000) -> tuple[float, float]:
    sampled = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return float(low), float(high)


def topology_effects(rows: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    delta = {}
    for group in parents.values():
        arms = {row["linguistic_arm"]: row for row in group}
        base = group[0]
        delta[(base["crossed_item_id"], base["stage52_story_form"], int(base["context_target_tokens"]), base["pressure_type"])] = (
            float(arms["negated_exclusion"]["binding_margin"])
            - float(arms["affirmative_direct"]["binding_margin"])
        )
    result = {}
    for item, form, _, _ in delta:
        if (item, form) in result:
            continue
        values = []
        for length in (1024, 2048):
            role = delta[(item, form, length, "role_decoy")]
            obj = delta[(item, form, length, "object_decoy")]
            joint = delta[(item, form, length, "role_object_decoy")]
            values.append(joint - 0.5 * (role + obj))
        result[(item, form)] = float(np.mean(values))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    with open(args.scores, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    effects = topology_effects(rows)
    items = sorted({item for item, _ in effects})
    rng = np.random.default_rng(5201)
    records = []
    pooled_saturation = []
    pooled_weakest_gain = []
    pooled_average_gain = []
    predicate_passes = 0
    for predicate in ("reportative", "factive"):
        saturation = []
        weakest_gain = []
        average_gain = []
        for item in items:
            active = effects[(item, "active_unembedded")]
            voice = effects[(item, "passive_unembedded")]
            local = effects[(item, f"local_{predicate}")]
            compound = effects[(item, f"passive_local_{predicate}")]
            additive = voice + local - active
            weakest = min(voice, local)
            average = 0.5 * (voice + local)
            saturation.append(compound - additive)
            weakest_gain.append(abs(compound - additive) - abs(compound - weakest))
            average_gain.append(abs(compound - additive) - abs(compound - average))
        sat = np.asarray(saturation); weak = np.asarray(weakest_gain); avg = np.asarray(average_gain)
        sat_low, sat_high = bootstrap(sat, rng)
        weak_low, weak_high = bootstrap(weak, rng)
        avg_low, avg_high = bootstrap(avg, rng)
        predicate_pass = sat_low > 0 and weak_low > 0 and avg_low > 0
        predicate_passes += int(predicate_pass)
        pooled_saturation.extend(sat.tolist()); pooled_weakest_gain.extend(weak.tolist()); pooled_average_gain.extend(avg.tolist())
        records.append({
            "predicate": predicate,
            "n_items": len(items),
            "mean_saturation_residual": float(sat.mean()),
            "saturation_ci_low": sat_low,
            "saturation_ci_high": sat_high,
            "weakest_mae_gain": float(weak.mean()),
            "weakest_gain_ci_low": weak_low,
            "weakest_gain_ci_high": weak_high,
            "average_mae_gain": float(avg.mean()),
            "average_gain_ci_low": avg_low,
            "average_gain_ci_high": avg_high,
            "predicate_gate_pass": int(predicate_pass),
        })
    pooled_sat = np.asarray(pooled_saturation)
    pooled_weak = np.asarray(pooled_weakest_gain)
    pooled_avg = np.asarray(pooled_average_gain)
    pooled_sat_ci = bootstrap(pooled_sat, rng)
    pooled_weak_ci = bootstrap(pooled_weak, rng)
    pooled_avg_ci = bootstrap(pooled_avg, rng)
    gates = {
        "pooled_subadditivity": pooled_sat_ci[0] > 0,
        "weakest_link_beats_additive": pooled_weak_ci[0] > 0,
        "average_saturation_beats_additive": pooled_avg_ci[0] > 0,
        "both_predicates_replicate": predicate_passes == 2,
    }
    promoted = all(gates.values())
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    with (output / "stage52_independent_saturation_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    decision = {
        "decision": "stage52_independent_subadditive_saturation_validated" if promoted else "stage52_independent_subadditive_saturation_not_validated",
        "n_score_rows": len(rows),
        "n_crossed_items": len(items),
        "gates": gates,
        "pooled_saturation_residual": {"mean": float(pooled_sat.mean()), "ci_low": pooled_sat_ci[0], "ci_high": pooled_sat_ci[1]},
        "allowed_now": "Claim an independent behavioral subadditive accessibility-saturation law." if promoted else "Retain Stage50-51 discovery and do not promote the saturation law.",
        "forbidden_now": "Behavioral saturation does not identify a hidden-state circuit or a unique min operator.",
    }
    (output / "stage52_independent_saturation_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
