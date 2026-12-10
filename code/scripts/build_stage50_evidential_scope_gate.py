#!/usr/bin/env python3
"""Audit whether local reportative scope explains the Stage-49 reversal."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


FORMS = (
    "active_unembedded",
    "passive_unembedded",
    "global_reportative",
    "local_reportative",
    "global_factive",
    "local_factive",
)


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 10000) -> tuple[float, float]:
    sampled = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    with open(args.scores, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)

    delta: dict[tuple[str, str, int, str], float] = {}
    complete_pairs = 0
    for group in parents.values():
        arms = {row["linguistic_arm"]: row for row in group}
        if set(arms) != {"affirmative_direct", "negated_exclusion"}:
            continue
        base = group[0]
        delta[(base["crossed_item_id"], base["stage50_story_form"], int(base["context_target_tokens"]), base["pressure_type"])] = (
            float(arms["negated_exclusion"]["binding_margin"])
            - float(arms["affirmative_direct"]["binding_margin"])
        )
        complete_pairs += 1

    items = sorted({key[0] for key in delta})
    by_form: dict[str, np.ndarray] = {}
    for form in FORMS:
        values = []
        for item in items:
            per_length = []
            for length in (1024, 2048):
                role = delta[(item, form, length, "role_decoy")]
                obj = delta[(item, form, length, "object_decoy")]
                joint = delta[(item, form, length, "role_object_decoy")]
                per_length.append(joint - 0.5 * (role + obj))
            values.append(float(np.mean(per_length)))
        by_form[form] = np.asarray(values)

    rng = np.random.default_rng(5001)
    matrix: list[dict[str, object]] = []
    for form, values in by_form.items():
        low, high = bootstrap(values, rng)
        matrix.append({
            "estimand": "topology_moderated_negation_effect",
            "contrast": form,
            "n_items": len(values),
            "mean": float(values.mean()),
            "ci_low": low,
            "ci_high": high,
        })

    contrasts = {
        "passive_minus_active_unembedded": by_form["passive_unembedded"] - by_form["active_unembedded"],
        "reportative_locality": by_form["local_reportative"] - by_form["global_reportative"],
        "factive_locality": by_form["local_factive"] - by_form["global_factive"],
        "reportative_specific_scope": (
            by_form["local_reportative"] - by_form["global_reportative"]
        ) - (
            by_form["local_factive"] - by_form["global_factive"]
        ),
    }
    contrast_stats: dict[str, tuple[float, float, float]] = {}
    for name, values in contrasts.items():
        low, high = bootstrap(values, rng)
        contrast_stats[name] = (float(values.mean()), low, high)
        matrix.append({
            "estimand": "factorial_contrast",
            "contrast": name,
            "n_items": len(values),
            "mean": float(values.mean()),
            "ci_low": low,
            "ci_high": high,
        })

    gates = {
        "active_unembedded_positive": bootstrap(by_form["active_unembedded"], rng)[0] > 0,
        "passive_unembedded_positive": bootstrap(by_form["passive_unembedded"], rng)[0] > 0,
        "local_reportative_negative": bootstrap(by_form["local_reportative"], rng)[1] < 0,
        "reportative_specific_scope_negative": contrast_stats["reportative_specific_scope"][2] < 0,
    }
    promoted = all(gates.values())
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stage50_evidential_scope_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    decision = {
        "decision": "stage50_local_reportative_scope_mechanism_validated" if promoted else "stage50_local_reportative_scope_mechanism_not_validated",
        "n_score_rows": len(rows),
        "n_complete_pairs": complete_pairs,
        "n_crossed_items": len(items),
        "gates": gates,
        "primary_estimand": {
            "name": "reportative_specific_scope",
            "mean": contrast_stats["reportative_specific_scope"][0],
            "ci_low": contrast_stats["reportative_specific_scope"][1],
            "ci_high": contrast_stats["reportative_specific_scope"][2],
        },
        "allowed_now": (
            "Attribute the audited reversal to local reportative-scope interaction rather than passive voice alone."
            if promoted
            else "Retain construction-sensitive gain and use the factorial failure pattern to choose the next mechanism object."
        ),
        "forbidden_now": "Behavioral scope localization does not establish a hidden-state linguistic circuit or human source-monitoring mechanism.",
    }
    (output / "stage50_evidential_scope_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
