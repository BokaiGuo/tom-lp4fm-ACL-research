#!/usr/bin/env python3
"""Audit the independent held-out linguistic-pressure replication.

The score file is intentionally audited separately from Stage-44 so that a
successful replication cannot be obtained by silently reusing Stage-44's
expected row and parent counts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


REQUIRED = {
    ("description_order", "role_first"),
    ("description_order", "state_first"),
    ("negation_evidential_wording", "affirmative_direct"),
    ("negation_evidential_wording", "negated_exclusion"),
    ("negation_evidential_wording", "source_explicit"),
    ("coreference_pronoun_ambiguity", "name_explicit"),
    ("coreference_pronoun_ambiguity", "pronoun_resolved"),
    ("coreference_pronoun_ambiguity", "pronoun_ambiguous"),
    ("role_label_vs_name", "role_label"),
    ("role_label_vs_name", "name_explicit"),
    ("original_description", "original"),
}

PAIRS = {
    "description_order": ("role_first", "state_first"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "role_label_vs_name": ("role_label", "name_explicit"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-parents", type=int, required=True)
    parser.add_argument("--stage-name", default="stage45")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with open(args.scores, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["parent_stimulus_id"], []).append(row)

    candidates = ("queried_belief", "reality", "other_agent", "object_distractor")
    finite = all(
        math.isfinite(float(row[f"{candidate}_logprob"]))
        for row in rows
        for candidate in candidates
    )
    paired = all(
        {(row["linguistic_axis"], row["linguistic_arm"]) for row in group} == REQUIRED
        for group in groups.values()
    )

    summary: list[dict[str, object]] = []
    for axis, arms in PAIRS.items():
        diffs: list[float] = []
        swaps = 0
        for group in groups.values():
            by_arm = {
                row["linguistic_arm"]: row
                for row in group
                if row["linguistic_axis"] == axis
            }
            if set(arms).issubset(by_arm):
                diffs.append(
                    float(by_arm[arms[1]]["binding_margin"])
                    - float(by_arm[arms[0]]["binding_margin"])
                )
                swaps += int(by_arm[arms[0]]["typed_argmax"] != by_arm[arms[1]]["typed_argmax"])
        values = np.asarray(diffs, dtype=float)
        rng = np.random.default_rng(4501)
        bootstrap = np.asarray(
            [values[rng.integers(0, len(values), len(values))].mean() for _ in range(4000)]
        )
        summary.append(
            {
                "linguistic_axis": axis,
                "arm_a": arms[0],
                "arm_b": arms[1],
                "n_parent_pairs": len(values),
                "mean_paired_binding_margin_delta": float(values.mean()),
                "median_paired_binding_margin_delta": float(np.median(values)),
                "bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
                "controller_swap_count": swaps,
            }
        )

    with open(output / f"{args.stage_name}_heldout_linguistic_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    expected_rows = args.expected_parents * len(REQUIRED)
    complete = len(rows) == expected_rows and len(groups) == args.expected_parents and finite and paired
    decision = {
        "decision": f"{args.stage_name}_heldout_linguistic_replication_complete" if complete else f"{args.stage_name}_heldout_linguistic_replication_failed",
        "n_rows": len(rows),
        "n_parent_groups": len(groups),
        "expected_rows": expected_rows,
        "expected_parent_groups": args.expected_parents,
        "finite_scores": finite,
        "complete_parent_pairing": paired,
        "allowed_now": "Compare the two preregistered stable Stage-44 language axes against this independent pressure-family replication; keep family-specific nulls visible.",
        "forbidden_now": "A replication on one held-out pressure pool does not establish universal psycholinguistic effects or hidden-state causal mediation.",
    }
    (output / f"{args.stage_name}_heldout_linguistic_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
