#!/usr/bin/env python3
"""Compare the primary query-only intervention with its continuation control.

This is an evidence-accounting utility for exploratory smoke runs.  It refuses
to compare runs unless their frozen model, score table, selected components,
and world split are identical.  The output is descriptive and can never make
the inputs claim-eligible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def require_equal(
    primary: Mapping[str, Any],
    control: Mapping[str, Any],
    key: str,
) -> None:
    if canonical(primary.get(key)) != canonical(control.get(key)):
        raise ValueError(f"Runs are not paired: field {key!r} differs")


def build_comparison(
    primary: Mapping[str, Any],
    control: Mapping[str, Any],
    primary_path: Path,
    control_path: Path,
) -> dict[str, Any]:
    if primary.get("intervention_scope") != "query_only":
        raise ValueError("Primary run must use intervention_scope=query_only")
    if control.get("intervention_scope") != "continuation_only":
        raise ValueError(
            "Control run must use intervention_scope=continuation_only"
        )
    if primary.get("claim_eligible") is not False:
        raise ValueError("Primary smoke run must remain claim_eligible=false")
    if control.get("claim_eligible") is not False:
        raise ValueError("Control smoke run must remain claim_eligible=false")
    for run_name, run in (("primary", primary), ("control", control)):
        replay = run.get("baseline_replay", {})
        if replay.get("gate_pass") is not True:
            raise ValueError(f"{run_name} baseline replay did not pass")

    for key in (
        "model_path",
        "model_config_sha256",
        "model_index_sha256",
        "tokenizer_sha256",
        "scores_path",
        "scores_sha256",
        "dtype",
        "seed",
        "layers",
        "top_k_per_layer",
        "selected_neurons_by_layer",
        "selection_cell",
        "split",
    ):
        require_equal(primary, control, key)

    primary_effect = primary["selected_intervention"]
    control_effect = control["selected_intervention"]
    query_hidden = float(primary_effect["hidden_margin_delta_mean"])
    continuation_hidden = float(control_effect["hidden_margin_delta_mean"])
    query_correct = float(primary_effect["correct_margin_delta_mean"])
    continuation_correct = float(control_effect["correct_margin_delta_mean"])
    ratio = None
    if continuation_hidden != 0.0:
        ratio = query_hidden / continuation_hidden

    winner_fields = (
        "correct_winner_preservation",
        "hidden_original_error_preservation",
        "hidden_rescue_rate",
    )
    return {
        "artifact_type": "acl2027_exploratory_intervention_scope_comparison",
        "evidence_class": "real_data_exploratory_smoke_comparison",
        "claim_eligible": False,
        "claim_boundary": (
            "A small world-disjoint smoke comparison can validate intervention "
            "semantics, but cannot pass Gate B or Gate C, establish a stable "
            "component basis, or license a mechanistic paper claim."
        ),
        "fixed_checkpoint_training": {
            "pretraining": False,
            "continued_pretraining": False,
            "fine_tuning": False,
            "lora": False,
            "weight_editing": False,
        },
        "paired_input_validation": {
            "same_model": True,
            "same_scores": True,
            "same_selected_components": True,
            "same_world_split": True,
            "both_baseline_replay_gates_pass": True,
        },
        "inputs": {
            "query_only": {
                "path": str(primary_path),
                "sha256": sha256(primary_path),
            },
            "continuation_only": {
                "path": str(control_path),
                "sha256": sha256(control_path),
            },
        },
        "hidden_margin": {
            "query_only_delta_mean": query_hidden,
            "continuation_only_delta_mean": continuation_hidden,
            "query_minus_continuation": query_hidden - continuation_hidden,
            "query_to_continuation_ratio": ratio,
        },
        "correct_margin": {
            "query_only_delta_mean": query_correct,
            "continuation_only_delta_mean": continuation_correct,
            "query_minus_continuation": query_correct - continuation_correct,
        },
        "winner_endpoints": {
            field: {
                "query_only": float(primary_effect[field]),
                "continuation_only": float(control_effect[field]),
            }
            for field in winner_fields
        },
        "small_control_warning": {
            "query_empirical_p": primary.get(
                "selected_hidden_effect_empirical_p_against_random"
            ),
            "continuation_empirical_p": control.get(
                "selected_hidden_effect_empirical_p_against_random"
            ),
            "interpretation": (
                "Only four random controls and six held-out rows per outcome "
                "were used; effect ratios and empirical p-values are descriptive."
            ),
        },
        "verdict": {
            "query_effect_exceeds_continuation_control": (
                query_hidden > continuation_hidden
            ),
            "winner_rescue_observed": bool(
                float(primary_effect["hidden_rescue_rate"]) > 0.0
            ),
            "gate_b_pass": False,
            "gate_c_pass": False,
            "status": "exploratory_semantics_check_only",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-only", required=True, type=Path)
    parser.add_argument("--continuation-only", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    print(
        "Comparing a frozen query-only intervention with its paired "
        "continuation-only negative control; this output remains exploratory."
    )
    result = build_comparison(
        load_json(args.query_only),
        load_json(args.continuation_only),
        args.query_only,
        args.continuation_only,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "query-minus-continuation hidden-margin delta: "
        f"{result['hidden_margin']['query_minus_continuation']:.6f}"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
