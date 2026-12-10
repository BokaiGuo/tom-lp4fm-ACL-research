#!/usr/bin/env python3
"""Decompose generation-risk failures without changing the frozen labels."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


KINDS = ("queried_belief", "reality", "other_agent", "object_distractor")
SCORE_FIELDS = {
    "queried_belief": "belief_logprob",
    "reality": "reality_logprob",
    "other_agent": "other_agent_logprob",
    "object_distractor": "object_distractor_logprob",
}


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
    records = []
    for row in rows:
        scores = {k: float(row[SCORE_FIELDS[k]]) for k in KINDS}
        winner = max(scores, key=scores.get)
        binary = scores["queried_belief"] > scores["reality"]
        mapped = row["generation_mapping_status"] == "mapped_unique"
        generated = row["generation_mapped_source_kind"] if mapped else "unmapped"
        hidden = binary and winner != "queried_belief"
        gen_error = mapped and generated != "queried_belief"
        records.append(
            {
                "binary": binary,
                "hidden": hidden,
                "mapped": mapped,
                "gen_error": gen_error,
                "winner": winner,
                "generated": generated,
                "margin_belief_vs_winner": scores["queried_belief"] - max(scores[k] for k in KINDS if k != "queried_belief"),
                "binary_margin": scores["queried_belief"] - scores["reality"],
                "linguistic_axis": row.get("linguistic_axis", "unknown"),
                "pressure_type": row.get("pressure_type", "unknown"),
            }
        )

    def rate(subset: list[dict[str, Any]], key: str) -> float | None:
        return mean([float(r[key]) for r in subset]) if subset else None

    pairwise = [r for r in records if r["binary"]]
    hidden = [r for r in pairwise if r["hidden"]]
    no_hidden = [r for r in pairwise if not r["hidden"]]
    mapped = [r for r in records if r["mapped"]]

    def grouped(field: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        groups = defaultdict(list)
        for r in records:
            groups[str(r[field])].append(r)
        for name, group in sorted(groups.items()):
            gb = [x for x in group if x["binary"]]
            out[name] = {
                "n": len(group),
                "binary_n": len(gb),
                "hidden_rate_given_binary": rate(gb, "hidden"),
                "generation_error_rate_given_binary": rate([x for x in gb if x["mapped"]], "gen_error"),
                "generation_error_rate_hidden": rate([x for x in gb if x["hidden"] and x["mapped"]], "gen_error"),
                "generation_error_rate_no_hidden": rate([x for x in gb if not x["hidden"] and x["mapped"]], "gen_error"),
            }
        return out

    return {
        "n_rows": len(records),
        "mapped_rate": rate(records, "mapped"),
        "pairwise_n": len(pairwise),
        "hidden_failures": len(hidden),
        "hidden_rate_given_pairwise": rate(pairwise, "hidden"),
        "generation_error_rate_given_hidden": rate([r for r in hidden if r["mapped"]], "gen_error"),
        "generation_error_rate_given_no_hidden": rate([r for r in no_hidden if r["mapped"]], "gen_error"),
        "generation_error_rate_given_pairwise": rate([r for r in pairwise if r["mapped"]], "gen_error"),
        "mean_belief_vs_winner_margin_hidden": mean([r["margin_belief_vs_winner"] for r in hidden]),
        "mean_belief_vs_winner_margin_no_hidden": mean([r["margin_belief_vs_winner"] for r in no_hidden]),
        "winner_counts_given_hidden": dict(Counter(r["winner"] for r in hidden)),
        "generated_counts_given_pairwise": dict(Counter(r["generated"] for r in pairwise if r["mapped"])),
        "by_linguistic_axis": grouped("linguistic_axis"),
        "by_pressure_type": grouped("pressure_type"),
        "interpretation": {
            "hidden_capture_failure": "If generation_error_rate_given_hidden is not greater than generation_error_rate_given_no_hidden, the full-set score winner does not predict free generation errors on this interface.",
            "mapping_failure": "A mapped_rate below 0.95 is an output-format/decoding failure, not evidence about candidate-set vulnerability.",
            "margin_check": "Margins describe whether hidden failures are near-ties; they do not establish a causal mechanism.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="label=CSV")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {"inputs": {}, "decision": "negative_result_diagnostic_complete"}
    for spec in args.input:
        label, raw = spec.split("=", 1)
        with Path(raw).open(encoding="utf-8", newline="") as handle:
            result["inputs"][label] = summarize(list(csv.DictReader(handle)))
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
