#!/usr/bin/env python3
"""Exploratory N0 audit: test the Stage-52 residual on score, probability, and rank scales."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def _softmax_margin(row: dict[str, str]) -> float:
    vals = [
        float(row[f"{name}_logprob"])
        for name in ("queried_belief", "reality", "other_agent", "object_distractor")
    ]
    probs = np.exp(np.asarray(vals) - max(vals))
    probs = probs / probs.sum()
    return float(probs[0] - max(probs[1:]))


def _rank_score(row: dict[str, str]) -> float:
    vals = {
        name: float(row[f"{name}_logprob"])
        for name in ("queried_belief", "reality", "other_agent", "object_distractor")
    }
    ordered = sorted(vals, key=lambda key: (-vals[key], key))
    return float(3 - ordered.index("queried_belief"))


def _top1(row: dict[str, str]) -> float:
    vals = {
        name: float(row[f"{name}_logprob"])
        for name in ("queried_belief", "reality", "other_agent", "object_distractor")
    }
    return float(vals["queried_belief"] > max(value for key, value in vals.items() if key != "queried_belief"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.scores.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # Reproduce the frozen Stage-52 gate exactly: first form the topology
    # contrast (joint - mean(singletons)) at each context length, then average
    # the two lengths, and only then fit the 2x2 construction interaction.
    # The earlier audit restricted this to role_decoy, which is a different
    # estimand and made its sign incomparable with the gate result.
    cells: dict[tuple[str, str, str, str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["pressure_type"] not in {"role_decoy", "object_decoy", "role_object_decoy"}:
            continue
        form = row["stage52_story_form"]
        if form not in {"active_unembedded", "passive_unembedded", "local_reportative", "passive_local_reportative", "local_factive", "passive_local_factive"}:
            continue
        key = (
            row["crossed_item_id"], row["pressure_type"], row["linguistic_arm"],
            form, int(row["context_target_tokens"]),
        )
        cells[key]["score"].append(float(row["binding_margin"]))
        cells[key]["probability"].append(_softmax_margin(row))
        cells[key]["rank"].append(_rank_score(row))
        cells[key]["top1"].append(_top1(row))
    # Per topology effect, matching scripts/build_stage52_independent_saturation_gate.py.
    deltas: dict[tuple[str, str, int, str], dict[str, float]] = {}
    for (item, pressure, arm, form, length), metrics in cells.items():
        deltas.setdefault((item, form, length, pressure), {})
        for metric, values in metrics.items():
            deltas[(item, form, length, pressure)][arm] = float(np.mean(values))

    by_item: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for item in sorted({key[0] for key in deltas}):
        forms = sorted({key[1] for key in deltas if key[0] == item})
        for form in forms:
            by_item[item].setdefault(form, {})
            for metric in ("score", "probability", "rank", "top1"):
                effects = []
                for length in (1024, 2048):
                    topo = {
                        pressure: deltas[(item, form, length, pressure)]
                        for pressure in ("role_decoy", "object_decoy", "role_object_decoy")
                        if (item, form, length, pressure) in deltas
                    }
                    if len(topo) != 3 or any(
                        set(topo[p]) != {"affirmative_direct", "negated_exclusion"}
                        for p in topo
                    ):
                        continue
                    role = topo["role_decoy"]["negated_exclusion"] - topo["role_decoy"]["affirmative_direct"]
                    obj = topo["object_decoy"]["negated_exclusion"] - topo["object_decoy"]["affirmative_direct"]
                    joint = topo["role_object_decoy"]["negated_exclusion"] - topo["role_object_decoy"]["affirmative_direct"]
                    effects.append(joint - 0.5 * (role + obj))
                if effects:
                    by_item[item][form][metric] = float(np.mean(effects))
    predicates: dict[str, dict[str, object]] = {}
    for predicate in ("reportative", "factive"):
        records = []
        for item, forms in sorted(by_item.items()):
            required = {"active_unembedded", "passive_unembedded", f"local_{predicate}", f"passive_local_{predicate}"}
            if not required.issubset(forms):
                continue
            row = {metric: {} for metric in ("score", "probability", "rank", "top1")}
            for metric in row:
                base = forms["active_unembedded"][metric]
                a = forms["passive_unembedded"][metric] - base
                b = forms[f"local_{predicate}"][metric] - base
                ab = forms[f"passive_local_{predicate}"][metric] - base
                row[metric] = {"A": a, "B": b, "AB": ab, "S": ab - a - b}
            records.append(row)
        summary = {}
        for metric in ("score", "probability", "rank", "top1"):
            values = np.asarray([r[metric]["S"] for r in records], dtype=float)
            summary[metric] = {
                "n_items": int(values.size),
                "mean_S": float(values.mean()) if values.size else None,
                "median_S": float(np.median(values)) if values.size else None,
                "positive_fraction": float(np.mean(values > 0)) if values.size else None,
                "negative_fraction": float(np.mean(values < 0)) if values.size else None,
            }
        predicates[predicate] = {"summary": summary, "records": records}
    output = {
        "schema_version": "acl2027_stage52_n0_probability_rank_audit_v1",
        "evidence_class": "real_data_exploratory_n0_audit",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "input": str(args.scores),
        "scale_definitions": {
            "score": "binding_margin from frozen Stage-52 CSV",
            "probability": "queried-belief softmax probability minus strongest competitor probability",
            "rank": "3 minus zero-indexed rank of queried belief among four candidates",
            "top1": "binary queried-belief full-set top-1 indicator",
            "S": "AB - A - B after matching Stage-52 topology contrast (joint - mean(role, object)) at each length and averaging lengths within crossed item",
        },
        "predicates": predicates,
        "interpretation": "N0 is only passed by a preregistered fresh confirmation run if the residual direction and uncertainty survive all scales; this post-hoc audit cannot establish that.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
