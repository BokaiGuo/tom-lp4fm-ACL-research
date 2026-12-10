#!/usr/bin/env python3
"""Validate the draft fixed-checkpoint Fu-Zheng inference-only design asset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


EXPECTED_ESTIMANDS = {
    "P": "I[s_i(b_i) > s_i(r_i)]",
    "F": "I[s_i(b_i) > max_{c in (C_i - {b_i})} s_i(c)]",
    "H": "P_i * (1 - F_i)",
    "W": "argmax_{c in C_i} s_i(c)",
    "V": "max_{c in (C_i - {b_i})} s_i(c | z) - s_i(b_i | z)",
}

REQUIRED_MUTATION_FLAGS = {
    "pretraining",
    "continued_pretraining",
    "fine_tuning",
    "lora_or_adapter_training",
    "weight_editing",
    "gradient_updates",
    "optimizer_steps",
}

REQUIRED_INVARIANTS = {
    "fixed_checkpoint_and_tokenizer",
    "unchanged_model_parameters",
    "same_world",
    "same_query",
    "same_licensed_candidate_identities",
    "same_correct_answer",
    "verbatim_candidate_strings",
    "semantic_equivalence",
    "joint_prompt_candidate_scoring_contract",
    "candidate_order_independently_balanced",
    "answer_query_last",
    "token_budget_controls",
    "split_disjointness",
    "exact_prompt_hashes",
    "separate_correct_error_fidelity",
    "real_data_no_mock_fallback",
}

EXPECTED_6A_REPRESENTATIONS = {
    "fluent_prose",
    "typed_source_table",
    "compact_symbolic_source_relation_notation",
}

EXPECTED_6A_DESCRIPTIONS = {
    "minimal_query_only",
    "source_complete_operational",
    "token_matched_irrelevant",
}

EXPECTED_6B_DEMO_BANKS = {
    "source_relation_matched_lexically_dissimilar_diverse_atomic",
    "surface_similar_source_relation_mismatched",
    "source_relation_matched_structurally_repeated",
    "source_relation_matched_compound_same_primitive_coverage",
    "irrelevant_token_matched",
}

REQUIRED_CITATIONS = {
    "fu2024_plateaus",
    "fu2024_general_cg",
    "fu2025_distributional_cg",
    "xuanyuan2025_task_description",
    "yang2026_schema_representation",
    "an2023_context_examples_cg",
    "an2023_skill_selection",
    "an2024_context_utilization",
    "liu2021_algebraic_recombination",
    "fu2026_hero",
}

REQUIRED_GATES = {
    "G0_design_integrity",
    "G1_task_description_context_utilization",
    "G2_demo_structure_beyond_surface",
    "G3_heldout_compositional_transfer",
    "G4_representation_stability",
    "G5_visible_choice_dependence",
    "G6_fixed_checkpoint_structural_context_linkage",
}

OFFICIAL_CITATION_HOSTS = {
    "aclanthology.org",
    "arxiv.org",
    "doi.org",
    "proceedings.neurips.cc",
    "proceedings.mlr.press",
}


def load_design(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Fu-Zheng design must be a JSON object")
    return payload


def _object_list_by_id(
    value: Any, field: str, errors: list[str]
) -> dict[str, dict[str, Any]]:
    if not isinstance(value, list) or not value:
        errors.append(f"{field} must be a non-empty list")
        return {}
    indexed: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            errors.append(f"{field}[{index}] must be an object")
            continue
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            errors.append(f"{field}[{index}].id must be a non-empty string")
            continue
        if item_id in indexed:
            errors.append(f"Duplicate {field} id: {item_id}")
            continue
        indexed[item_id] = item
    return indexed


def _string_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item for item in value if isinstance(item, str)}


def validate_design(payload: dict[str, Any], repo_root: Path) -> list[str]:
    errors: list[str] = []

    if payload.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")

    active_protocol = payload.get("active_protocol")
    if not isinstance(active_protocol, str) or not (repo_root / active_protocol).is_file():
        errors.append("active_protocol must resolve to an existing file")

    status = payload.get("artifact_status")
    if not isinstance(status, dict):
        errors.append("artifact_status must be an object")
    else:
        if status.get("status") != "draft":
            errors.append("artifact_status.status must remain 'draft'")
        if status.get("registration_status") != (
            "internal_design_draft_not_externally_timestamped"
        ):
            errors.append("registration_status must identify an internal draft")
        if status.get("is_external_preregistration") is not False:
            errors.append("draft must not claim to be an external preregistration")
        if status.get("externally_timestamped") is not False:
            errors.append("draft must not claim to be externally timestamped")
        if status.get("claim_eligible") is not False:
            errors.append("draft design must not be claim eligible")

    scope = payload.get("scope")
    if not isinstance(scope, dict):
        errors.append("scope must be an object")
    else:
        if scope.get("checkpoint_policy") != "fixed_immutable_checkpoint_and_tokenizer":
            errors.append("scope must require a fixed immutable checkpoint and tokenizer")
        if scope.get("inference_only") is not True:
            errors.append("scope.inference_only must be true")
        if scope.get("authorizes_model_execution") is not False:
            errors.append("this draft must not authorize model execution")

        mutation_flags = scope.get("parameter_mutation")
        if not isinstance(mutation_flags, dict):
            errors.append("scope.parameter_mutation must be an object")
        else:
            for flag in sorted(REQUIRED_MUTATION_FLAGS):
                if mutation_flags.get(flag) is not False:
                    errors.append(f"parameter_mutation.{flag} must be false")

        prohibited = _string_set(scope.get("prohibited_operations"))
        for operation in sorted(REQUIRED_MUTATION_FLAGS - prohibited):
            errors.append(f"prohibited_operations must include {operation}")

    estimands = _object_list_by_id(payload.get("estimands"), "estimands", errors)
    if set(estimands) != set(EXPECTED_ESTIMANDS):
        errors.append("estimands must contain exactly P, F, H, W, and V")
    for estimand_id, expected_formula in EXPECTED_ESTIMANDS.items():
        record = estimands.get(estimand_id)
        if record is not None and record.get("formula") != expected_formula:
            errors.append(
                f"estimand {estimand_id} formula must be {expected_formula!r}"
            )
    estimand_w = estimands.get("W", {})
    tie_policy = estimand_w.get("tie_policy")
    if not isinstance(tie_policy, dict) or not (
        tie_policy.get("status") == "tolerance_pending_future_protocol_freeze"
        and tie_policy.get("report_ties_separately") is True
        and tie_policy.get("ties_count_as_success") is False
    ):
        errors.append("estimand W requires the explicit pending-freeze tie policy")

    derived = _object_list_by_id(
        payload.get("derived_estimands"), "derived_estimands", errors
    )
    for derived_id in ("A_correct", "A_error"):
        if derived_id not in derived:
            errors.append(f"derived estimands must include separate {derived_id}")

    invariants = _object_list_by_id(payload.get("invariants"), "invariants", errors)
    for invariant_id in sorted(REQUIRED_INVARIANTS - set(invariants)):
        errors.append(f"required invariant missing: {invariant_id}")
    for invariant_id, invariant in invariants.items():
        if not isinstance(invariant.get("requirement"), str) or not invariant["requirement"]:
            errors.append(f"invariant {invariant_id} needs a non-empty requirement")
        if not isinstance(invariant.get("failure_action"), str) or not invariant["failure_action"]:
            errors.append(f"invariant {invariant_id} needs a non-empty failure_action")

    blocks = _object_list_by_id(payload.get("blocks"), "blocks", errors)
    if set(blocks) != {"6A", "6B"}:
        errors.append("blocks must contain exactly Block 6A and 6B")

    block_6a = blocks.get("6A", {})
    factors_6a = block_6a.get("factors", {}) if isinstance(block_6a, dict) else {}
    if not isinstance(factors_6a, dict):
        factors_6a = {}
    representation = factors_6a.get("representation", {})
    description = factors_6a.get("task_description", {})
    representations = _string_set(
        representation.get("levels") if isinstance(representation, dict) else None
    )
    descriptions = _string_set(
        description.get("levels") if isinstance(description, dict) else None
    )
    if representations != EXPECTED_6A_REPRESENTATIONS:
        errors.append("Block 6A representation levels must match the active protocol")
    if descriptions != EXPECTED_6A_DESCRIPTIONS:
        errors.append("Block 6A task-description levels must match the active protocol")
    support = factors_6a.get("context_support", {})
    if not isinstance(support, dict) or support.get("levels") != [0, 1, 2, 4]:
        errors.append("Block 6A context support levels must be [0, 1, 2, 4]")
    sentinel = factors_6a.get("no_description_sentinel", {})
    if not isinstance(sentinel, dict) or sentinel.get("enabled") is not True:
        errors.append("Block 6A must include the no-description identification sentinel")

    block_6b = blocks.get("6B", {})
    factors_6b = block_6b.get("factors", {}) if isinstance(block_6b, dict) else {}
    if not isinstance(factors_6b, dict):
        factors_6b = {}
    demo_bank = factors_6b.get("demonstration_bank", {})
    demo_levels = _string_set(
        demo_bank.get("levels") if isinstance(demo_bank, dict) else None
    )
    if demo_levels != EXPECTED_6B_DEMO_BANKS:
        errors.append("Block 6B demonstration-bank levels must match the active protocol")
    position = factors_6b.get("position", {})
    position_levels = _string_set(
        position.get("levels") if isinstance(position, dict) else None
    )
    if position_levels != {"early", "middle", "late"}:
        errors.append("Block 6B position levels must be early, middle, and late")
    if not isinstance(position, dict) or position.get("answer_query_last") is not True:
        errors.append("Block 6B must keep the answer query last")
    recursive = factors_6b.get("heldout_recursive_split", {})
    if not isinstance(recursive, dict) or recursive.get("enabled") is not True:
        errors.append("Block 6B must include an enabled held-out recursive split")
    elif recursive.get("is_training_curriculum") is not False:
        errors.append("Block 6B recursive split must not be a training curriculum")

    for block_id, block in blocks.items():
        required_ids = _string_set(block.get("required_invariant_ids"))
        unknown = required_ids - set(invariants)
        if unknown:
            errors.append(
                f"Block {block_id} references unknown invariants: {sorted(unknown)}"
            )
        primary_ids = _string_set(block.get("primary_estimand_ids"))
        if primary_ids != {"H", "W", "V"}:
            errors.append(f"Block {block_id} primary estimands must be H, W, and V")

    separation = payload.get("candidate_set_estimand_separation")
    if not isinstance(separation, dict):
        errors.append("candidate_set_estimand_separation must be an object")
    else:
        offline = separation.get("offline_evaluator_audit")
        if not isinstance(offline, dict):
            errors.append("offline evaluator audit must be an object")
        elif not (
            offline.get("candidate_list_visible_in_prompt") is False
            and offline.get("prompt_unchanged_across_audit_set_expansion") is True
            and offline.get("score_all_licensed_continuations_against_same_prompt")
            is True
            and offline.get("estimand") == "candidate_set_identifiability"
            and offline.get("causal_choice_set_claim_allowed") is False
        ):
            errors.append(
                "offline evaluator audit must use one unchanged prompt, hidden "
                "candidate lists, and forbid causal choice-set claims"
            )

        visible = separation.get("visible_choice_arm")
        if not isinstance(visible, dict):
            errors.append("visible-choice arm must be an object")
        elif not (
            visible.get("candidate_list_visible_in_prompt") is True
            and visible.get("prompt_changes_with_visible_set") is True
            and visible.get("rescore_under_each_visible_set") is True
            and visible.get("candidate_order_balance") == "cyclic"
            and visible.get("candidate_label_balance") == "cyclic"
            and visible.get("estimand") == "contextual_choice_set_dependence"
        ):
            errors.append(
                "visible-choice arm must show each set, rescore it, and cyclically "
                "balance candidate order and labels"
            )
        if separation.get("pooling_prohibited") is not True:
            errors.append("offline and visible-choice estimands must never be pooled")
        if separation.get("separate_reporting_required") is not True:
            errors.append("offline and visible-choice estimands require separate reporting")

    gates = _object_list_by_id(payload.get("decision_gates"), "decision_gates", errors)
    if not gates:
        errors.append("at least one decision gate is required")
    for gate_id in sorted(REQUIRED_GATES - set(gates)):
        errors.append(f"required decision gate missing: {gate_id}")
    for gate_id, gate in gates.items():
        if gate.get("status") != "not_run":
            errors.append(f"draft gate {gate_id} must have status='not_run'")
        if not isinstance(gate.get("pass_condition"), str) or not gate["pass_condition"]:
            errors.append(f"gate {gate_id} needs a non-empty pass_condition")
        falsifiers = gate.get("falsifiers")
        if not isinstance(falsifiers, list) or not falsifiers or not all(
            isinstance(item, str) and item for item in falsifiers
        ):
            errors.append(f"gate {gate_id} needs non-empty falsifiers")
        if not isinstance(gate.get("on_fail"), str) or not gate["on_fail"]:
            errors.append(f"gate {gate_id} needs a non-empty on_fail action")

    citations = _object_list_by_id(payload.get("citations"), "citations", errors)
    for citation_id in sorted(REQUIRED_CITATIONS - set(citations)):
        errors.append(f"required citation missing: {citation_id}")
    for citation_id, citation in citations.items():
        authors = citation.get("authors")
        if not isinstance(authors, list) or not authors or not all(
            isinstance(author, str) and author for author in authors
        ):
            errors.append(f"citation {citation_id} needs a non-empty author list")
        if not isinstance(citation.get("title"), str) or not citation["title"]:
            errors.append(f"citation {citation_id} needs a title")
        if not isinstance(citation.get("year"), int):
            errors.append(f"citation {citation_id} needs an integer year")
        url = citation.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            errors.append(f"citation {citation_id} needs an official https URL")
        elif urlparse(url).hostname not in OFFICIAL_CITATION_HOSTS:
            errors.append(f"citation {citation_id} needs an official source host")
        if citation.get("record_type") not in {
            "peer_reviewed_conference",
            "peer_reviewed_journal",
            "preprint",
        }:
            errors.append(f"citation {citation_id} has an invalid record_type")
        if not isinstance(citation.get("transfer_boundary"), str) or not citation[
            "transfer_boundary"
        ]:
            errors.append(f"citation {citation_id} needs a transfer_boundary")

    validation_contract = payload.get("validation_contract")
    if not isinstance(validation_contract, dict):
        errors.append("validation_contract must be an object")
    else:
        for field in ("validator", "tests"):
            path = validation_contract.get(field)
            if not isinstance(path, str) or not (repo_root / path).is_file():
                errors.append(f"validation_contract.{field} must resolve to a file")
        if validation_contract.get("model_execution_required_for_validation") is not False:
            errors.append("validation must not require model execution")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--design",
        type=Path,
        default=Path(
            "acl2027_workspace/fu_zheng_inference_only_design_20261120.json"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    design_path = args.design
    if not design_path.is_absolute():
        design_path = args.repo_root / design_path

    try:
        payload = load_design(design_path)
        errors = validate_design(payload, args.repo_root)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors = [str(exc)]
        payload = {}

    report = {
        "design": str(design_path),
        "artifact_id": payload.get("artifact_id"),
        "status": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
