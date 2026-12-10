#!/usr/bin/env python3
"""Diagnose the remaining query-aligned generation heterogeneity.

This report is descriptive: it keeps the complete-sequence hidden-failure
definition fixed and decomposes free-generation errors by provenance topology
and emitted source.  It is not a post-hoc replacement for the pooled gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def annotate(row: dict[str, str]) -> tuple[bool, bool]:
    scores = {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }
    pairwise = scores["queried_belief"] > scores["reality"]
    hidden = pairwise and max(scores, key=scores.get) != "queried_belief"
    return pairwise, hidden


def summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
    selected = []
    for row in rows:
        pairwise, hidden = annotate(row)
        if not pairwise:
            continue
        emitted = row.get("generation_mapped_source_kind", "")
        error = emitted not in {"queried_belief", ""}
        selected.append(
            {
                "hidden": hidden,
                "error": error,
                "emitted": emitted or "unmapped",
                "belief_minus_reality": float(row["belief_logprob"])
                - float(row["reality_logprob"]),
                "binding_margin": float(row["belief_logprob"])
                - max(
                    float(row[k])
                    for k in (
                        "reality_logprob",
                        "other_agent_logprob",
                        "object_distractor_logprob",
                    )
                ),
            }
        )
    errors = [x for x in selected if x["error"]]
    hidden = [x for x in selected if x["hidden"]]
    visible = [x for x in selected if not x["hidden"]]
    def rate(xs: list[dict[str, Any]], key: str = "error") -> float | None:
        return sum(bool(x[key]) for x in xs) / len(xs) if xs else None
    def mean(xs: list[dict[str, Any]], key: str) -> float | None:
        return statistics.mean(x[key] for x in xs) if xs else None
    return {
        "rows": len(rows),
        "pairwise_correct": len(selected),
        "hidden_failures": len(hidden),
        "generation_errors": len(errors),
        "generation_error_rate": rate(selected),
        "generation_error_given_hidden": rate(hidden),
        "generation_error_given_no_hidden": rate(visible),
        "emitted_source_counts": {
            source: sum(x["emitted"] == source for x in selected)
            for source in ("queried_belief", "reality", "other_agent", "object_distractor", "unmapped")
        },
        "error_source_counts": {
            source: sum(x["emitted"] == source for x in errors)
            for source in ("reality", "other_agent", "object_distractor", "unmapped")
        },
        "mean_belief_minus_reality": mean(selected, "belief_minus_reality"),
        "mean_belief_minus_reality_error": mean(errors, "belief_minus_reality"),
        "mean_belief_minus_reality_no_error": mean(
            [x for x in selected if not x["error"]], "belief_minus_reality"
        ),
        "mean_binding_margin_error": mean(errors, "binding_margin"),
        "mean_binding_margin_no_error": mean(
            [x for x in selected if not x["error"]], "binding_margin"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input)
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 720 or len({r["stimulus_id"] for r in rows}) != 720:
        raise ValueError("expected 720 unique complete-sequence rows")
    reports = {
        topology: summarize([r for r in rows if r["pressure_type"] == topology])
        for topology in ("object_decoy", "role_decoy", "role_object_decoy")
    }
    output = {
        "decision": "query_aligned_generation_topology_mechanism_diagnosis",
        "input": str(source),
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "reports": reports,
        "interpretation": {
            "object_decoy": (
                "A reality-dominated generation error with no corresponding pooled "
                "hidden-score failure is an interface/topology dissociation; it is "
                "not evidence that the mapping parser failed."
            ),
            "claim_boundary": (
                "Descriptive mechanism diagnosis only. Do not replace the pooled "
                "query-aligned gate with a favourable topology subset."
            ),
        },
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
