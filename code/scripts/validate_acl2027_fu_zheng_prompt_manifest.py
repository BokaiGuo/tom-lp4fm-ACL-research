#!/usr/bin/env python3
"""Validate draft ACL 2027 Fu--Zheng prompt-manifest bundles."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_acl2027_fu_zheng_prompt_manifest import (  # noqa: E402
    CANDIDATE_ROLES,
    DEMO_BANKS,
    POSITIONS,
    REPRESENTATIONS,
    SUPPORT_LEVELS,
    TASK_DESCRIPTIONS,
    digest_json,
    digest_text,
    read_jsonl,
    sha256,
    word_count,
)


FILES = (
    "block6a_offline_audit.jsonl",
    "block6a_visible_choice_arm.jsonl",
    "block6b_demo_position.jsonl",
)
UNSUPPORTED_6B = {
    "surface_similar_source_relation_mismatched",
    "source_relation_matched_compound_same_primitive_coverage",
}


def _error(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def _common_row_errors(row: dict[str, Any], errors: list[str]) -> None:
    prefix = str(row.get("cell_id", "<missing-cell-id>"))
    _error(errors, row.get("claim_eligible") is False, f"{prefix}: claim_eligible must be false")
    _error(
        errors,
        row.get("scoring_authorized") is False,
        f"{prefix}: scoring_authorized must be false",
    )
    candidates = row.get("candidate_answers")
    _error(
        errors,
        isinstance(candidates, dict) and set(candidates) == set(CANDIDATE_ROLES),
        f"{prefix}: candidate role set changed",
    )
    if isinstance(candidates, dict) and set(candidates) == set(CANDIDATE_ROLES):
        _error(
            errors,
            row.get("candidate_identity_sha256") == digest_json(candidates),
            f"{prefix}: candidate identity hash mismatch",
        )
        _error(
            errors,
            row.get("correct_candidate_role") == "queried_belief"
            and row.get("correct_candidate_string") == candidates["queried_belief"],
            f"{prefix}: correct identity or string changed",
        )
    prompt = row.get("prompt")
    if prompt is None:
        _error(
            errors,
            row.get("prompt_sha256") is None,
            f"{prefix}: null prompt must have null hash",
        )
    else:
        _error(
            errors,
            row.get("prompt_sha256") == digest_text(str(prompt)),
            f"{prefix}: prompt hash mismatch",
        )
        _error(errors, str(prompt).endswith("Answer:"), f"{prefix}: query must remain last")
    metadata = row.get("token_budget_metadata", {})
    _error(
        errors,
        metadata.get("exact_model_token_count") is None
        and metadata.get("exact_model_token_count_status")
        == "pending_checkpoint_tokenizer_freeze",
        f"{prefix}: exact tokenizer budget must remain pending",
    )


def validate_bundle(directory: Path) -> list[str]:
    errors: list[str] = []
    decision_path = directory / "manifest_decision.json"
    if not decision_path.exists():
        return ["manifest_decision.json is missing"]
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    rows_by_file: dict[str, list[dict[str, Any]]] = {}
    for name in FILES:
        path = directory / name
        if not path.exists():
            errors.append(f"{name} is missing")
            continue
        rows_by_file[name] = read_jsonl(path)
        expected = decision.get("outputs", {}).get(name, {})
        _error(errors, expected.get("sha256") == sha256(path), f"{name}: file hash mismatch")
        _error(
            errors,
            expected.get("rows") == len(rows_by_file[name]),
            f"{name}: row count mismatch",
        )
    if len(rows_by_file) != len(FILES):
        return errors

    _error(
        errors,
        decision.get("artifact_status")
        == "internal_design_draft_not_frozen_not_preregistered",
        "decision must remain an unregistered draft",
    )
    _error(errors, decision.get("is_external_preregistration") is False, "draft cannot be preregistered")
    _error(errors, decision.get("scoring_authorized") is False, "draft cannot authorize scoring")
    _error(errors, decision.get("model_execution_performed") is False, "builder cannot report a model run")

    offline = rows_by_file["block6a_offline_audit.jsonl"]
    visible = rows_by_file["block6a_visible_choice_arm.jsonl"]
    block6b = rows_by_file["block6b_demo_position.jsonl"]
    all_rows = offline + visible + block6b
    cell_ids = [str(row.get("cell_id")) for row in all_rows]
    _error(errors, len(cell_ids) == len(set(cell_ids)), "cell IDs must be globally unique")
    for row in all_rows:
        _common_row_errors(row, errors)

    target_worlds = decision.get("selection_contract", {}).get("target_world_ids", [])
    sentinel_worlds = set(target_worlds[:3])
    expected_offline = len(target_worlds) * len(REPRESENTATIONS) * len(TASK_DESCRIPTIONS) * len(SUPPORT_LEVELS)
    expected_offline += len(sentinel_worlds) * len(REPRESENTATIONS) * len(SUPPORT_LEVELS)
    _error(errors, len(offline) == expected_offline, "Block 6A factorial is incomplete")
    _error(
        errors,
        all(row.get("candidate_list_visible_in_prompt") is False for row in offline),
        "offline evaluator audit cannot expose a candidate list",
    )
    _error(
        errors,
        all(row.get("causal_choice_set_claim_allowed") is False for row in offline),
        "offline evaluator audit cannot license choice-set causality",
    )
    factorial = Counter(
        (
            row["world_id"],
            row["representation"],
            row["task_description"],
            row["context_support"],
        )
        for row in offline
    )
    _error(errors, set(factorial.values()) == {1}, "Block 6A cells must occur exactly once")
    source_complete_counts: dict[tuple[str, str, int], int] = {}
    for row in offline:
        key = (row["world_id"], row["representation"], row["context_support"])
        if row["task_description"] == "source_complete_operational":
            source_complete_counts[key] = row["description_whitespace_tokens"]
    for row in offline:
        if row["task_description"] == "token_matched_irrelevant":
            key = (row["world_id"], row["representation"], row["context_support"])
            _error(
                errors,
                row["description_whitespace_tokens"] == source_complete_counts.get(key),
                f"{row['cell_id']}: irrelevant description is not whitespace-budget matched",
            )

    family_candidates: dict[str, set[str]] = defaultdict(set)
    family_correct: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in offline:
        family_candidates[row["world_id"]].add(canonical_candidate(row))
        family_correct[row["world_id"]].add(
            (row["correct_candidate_role"], row["correct_candidate_string"])
        )
    _error(
        errors,
        all(len(values) == 1 for values in family_candidates.values()),
        "candidate strings changed across a Block 6A world family",
    )
    _error(
        errors,
        all(len(values) == 1 for values in family_correct.values()),
        "correct identity changed across a Block 6A world family",
    )

    expected_visible = len(target_worlds) * (2 + 4)
    _error(errors, len(visible) == expected_visible, "visible-choice rotation grid is incomplete")
    _error(
        errors,
        all(row.get("candidate_list_visible_in_prompt") is True for row in visible),
        "visible-choice rows must expose answer options",
    )
    _error(
        errors,
        all(row.get("arm") == "visible_choice_arm" for row in visible)
        and all(row.get("arm") == "offline_evaluator_audit" for row in offline),
        "offline and visible-choice arms are pooled or mislabeled",
    )
    rotations = Counter((row["world_id"], row["visible_set_condition"]) for row in visible)
    for (world, condition), count in rotations.items():
        expected = 2 if condition == "pairwise_belief_reality" else 4
        _error(errors, count == expected, f"{world}/{condition}: incomplete cyclic rotations")

    expected_6b = len(target_worlds) * len(DEMO_BANKS) * len(POSITIONS)
    _error(errors, len(block6b) == expected_6b, "Block 6B cell inventory is incomplete")
    _error(
        errors,
        all(row.get("cell_status") == "pending_not_scoring_authorized" for row in block6b),
        "Block 6B source-limited cells must remain pending",
    )
    for row in block6b:
        if row["demonstration_bank"] in UNSUPPORTED_6B:
            _error(
                errors,
                row.get("prompt") is None and bool(row.get("pending_reasons")),
                f"{row['cell_id']}: unsupported 6B cell must fail closed without a prompt",
            )
    position_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in block6b:
        position_groups[(row["world_id"], row["demonstration_bank"])].append(row)
    for key, group in position_groups.items():
        rendered = [row for row in group if row.get("prompt") is not None]
        if rendered:
            _error(
                errors,
                {row["position"] for row in rendered} == set(POSITIONS),
                f"{key}: rendered position grid incomplete",
            )
            _error(
                errors,
                len({row["position_content_multiset_sha256"] for row in rendered}) == 1,
                f"{key}: position changes content instead of order only",
            )
            _error(
                errors,
                len({row["token_budget_metadata"]["whitespace_tokens"] for row in rendered}) == 1,
                f"{key}: position cells differ in whitespace token budget",
            )

    _error(
        errors,
        decision.get("split_audit", {}).get("heldout_transfer_claim_allowed") is False
        and decision.get("split_audit", {}).get("lexicon_disjoint") is False,
        "source-limited diagnostic partitions must not license held-out transfer",
    )
    _error(
        errors,
        decision.get("block6b_source_coverage", {}).get("full_6B_ready") is False,
        "full Block 6B cannot be marked ready from this source asset",
    )
    return errors


def canonical_candidate(row: dict[str, Any]) -> str:
    return json.dumps(row["candidate_answers"], ensure_ascii=False, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    errors = validate_bundle(args.manifest_dir)
    report = {
        "decision": "PASS" if not errors else "FAIL",
        "manifest_dir": str(args.manifest_dir),
        "errors": errors,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
