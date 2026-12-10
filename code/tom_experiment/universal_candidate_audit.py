"""Model-agnostic candidate-set auditing primitives.

The audit operates on candidate continuations, not free-form generated text.
This makes answer coverage independent of output length, formatting, and
candidate-string aliases while retaining the original candidate provenance.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping


KINDS = ("queried_belief", "reality", "other_agent", "object_distractor")


def fixed_option_labels() -> dict[str, str]:
    """Return the stable provenance-to-label map used by constrained audits."""
    return {kind: chr(ord("A") + index) for index, kind in enumerate(KINDS)}


def parse_candidates(row: Mapping[str, Any]) -> dict[str, str]:
    raw = row.get("candidate_answers_json")
    candidates = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(candidates, dict):
        raise ValueError("candidate_answers_json must decode to an object")
    missing = set(KINDS) - set(candidates)
    extra = set(candidates) - set(KINDS)
    if missing or extra:
        raise ValueError(f"candidate keys mismatch; missing={sorted(missing)} extra={sorted(extra)}")
    values = {kind: str(candidates[kind]) for kind in KINDS}
    if any(not value.strip() for value in values.values()):
        raise ValueError("candidate answers must be non-empty")
    if len(set(values.values())) != len(values):
        raise ValueError("candidate answers must be distinct")
    return values


def candidate_set_metrics(scores: Mapping[str, float]) -> dict[str, Any]:
    """Return pairwise/full-set decisions with deterministic strict tie handling."""
    missing = set(KINDS) - set(scores)
    if missing:
        raise ValueError(f"scores missing candidate kinds: {sorted(missing)}")
    values = {kind: float(scores[kind]) for kind in KINDS}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("candidate scores must be finite")
    belief = values["queried_belief"]
    pairwise_pass = belief > values["reality"]
    max_score = max(values.values())
    winners = [kind for kind, value in values.items() if value == max_score]
    full_set_pass = winners == ["queried_belief"]
    winner = winners[0] if len(winners) == 1 else "tie"
    competitors = {kind: values[kind] for kind in KINDS if kind != "queried_belief"}
    strongest_competitor = max(competitors, key=competitors.get)
    return {
        "pairwise_pass": pairwise_pass,
        "full_set_pass": full_set_pass,
        "hidden_failure": pairwise_pass and not full_set_pass,
        "full_set_winner": winner,
        "strongest_competitor": strongest_competitor,
        "belief_minus_reality": belief - values["reality"],
        "belief_minus_strongest_competitor": belief - competitors[strongest_competitor],
        "tie_for_max": len(winners) > 1,
    }
