#!/usr/bin/env python3
"""Translate the frozen Qwen3 audit into a paper-facing claim boundary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    audit = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    gates = audit["gates"]
    predicate_pass = bool(gates["both_predicates_replicate"])
    predictor_passes = sum(
        bool(gates[name])
        for name in ("weakest_link_beats_additive", "average_saturation_beats_additive")
    )
    all_pass = all(bool(value) for value in gates.values())
    any_signal = predicate_pass or predictor_passes > 0 or bool(gates["pooled_subadditivity"])

    if all_pass:
        tier = "cross_checkpoint_saturation_validated"
        allowed = "Claim cross-checkpoint behavioral source-accessibility saturation for the two tested instruction-tuned checkpoints."
        title_scope = "plural_foundation_models_allowed_for_tested_checkpoints"
    elif any_signal:
        tier = "architecture_or_training_sensitive_partial_replication"
        allowed = "Claim a checkpoint-sensitive boundary: at least one preregistered saturation signature transfers, but the full law does not."
        title_scope = "avoid_unqualified_plural"
    else:
        tier = "qwen25_checkpoint_specific_boundary"
        allowed = "Claim the saturation law only for Qwen2.5-7B-Instruct and report Qwen3-8B as a frozen specificity boundary."
        title_scope = "singular_foundation_model_required"

    result = {
        "decision": tier,
        "source_audit_decision": audit["decision"],
        "gates": gates,
        "predicate_gate_pass": predicate_pass,
        "predictor_gate_pass_count": predictor_passes,
        "title_scope": title_scope,
        "allowed_now": allowed,
        "forbidden_now": "Do not claim broad model-family transfer, a hidden-state circuit, a unique min operator, or human psycholinguistic universality.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
