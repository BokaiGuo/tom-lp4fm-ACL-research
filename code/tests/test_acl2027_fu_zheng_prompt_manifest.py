from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_acl2027_fu_zheng_prompt_manifest import (  # noqa: E402
    CANDIDATE_ROLES,
    DEMO_BANKS,
    POSITIONS,
    REPRESENTATIONS,
    SUPPORT_LEVELS,
    TASK_DESCRIPTIONS,
    build_bundle,
    digest_text,
    emit_bundle,
    read_jsonl,
    word_count,
)
from scripts.validate_acl2027_fu_zheng_prompt_manifest import (  # noqa: E402
    validate_bundle,
)


SOURCE = ROOT / "runs/coling2027_fresh_bridge_replication_20261009/source.jsonl"
DESIGN = ROOT / "acl2027_workspace/fu_zheng_inference_only_design_20261120.json"


def test_builder_is_byte_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    emit_bundle(SOURCE, DESIGN, first)
    emit_bundle(SOURCE, DESIGN, second)
    for name in (
        "block6a_offline_audit.jsonl",
        "block6a_visible_choice_arm.jsonl",
        "block6b_demo_position.jsonl",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_block6a_has_complete_bounded_factorial_and_sentinel() -> None:
    bundles, decision = build_bundle(SOURCE, DESIGN)
    rows = bundles["block6a_offline_audit.jsonl"]
    worlds = decision["selection_contract"]["target_world_ids"]
    expected = len(worlds) * len(REPRESENTATIONS) * len(TASK_DESCRIPTIONS) * len(SUPPORT_LEVELS)
    expected += 3 * len(REPRESENTATIONS) * len(SUPPORT_LEVELS)
    assert len(rows) == expected == 468
    sentinel = [row for row in rows if row["task_description"] == "no_description_sentinel"]
    assert len(sentinel) == 36
    assert {row["world_id"] for row in sentinel} == set(worlds[:3])
    assert {row["representation"] for row in rows} == set(REPRESENTATIONS)
    assert {row["context_support"] for row in rows} == set(SUPPORT_LEVELS)


def test_block6a_preserves_candidates_correct_identity_and_hashes() -> None:
    bundles, _ = build_bundle(SOURCE, DESIGN)
    by_world: dict[str, list[dict]] = {}
    for row in bundles["block6a_offline_audit.jsonl"]:
        by_world.setdefault(row["world_id"], []).append(row)
        assert row["prompt_sha256"] == digest_text(row["prompt"])
        assert row["correct_candidate_role"] == "queried_belief"
        assert row["correct_candidate_string"] == row["candidate_answers"]["queried_belief"]
        assert set(row["candidate_answers"]) == set(CANDIDATE_ROLES)
        assert row["scoring_authorized"] is False
    for family in by_world.values():
        assert len({json.dumps(row["candidate_answers"], sort_keys=True) for row in family}) == 1
        assert len({row["correct_candidate_string"] for row in family}) == 1


def test_irrelevant_description_matches_source_complete_whitespace_budget() -> None:
    bundles, _ = build_bundle(SOURCE, DESIGN)
    rows = bundles["block6a_offline_audit.jsonl"]
    grouped: dict[tuple[str, str, int], dict[str, dict]] = {}
    for row in rows:
        key = (row["world_id"], row["representation"], row["context_support"])
        grouped.setdefault(key, {})[row["task_description"]] = row
    for descriptions in grouped.values():
        relevant = descriptions["source_complete_operational"]
        irrelevant = descriptions["token_matched_irrelevant"]
        assert word_count(relevant["description_text"]) == word_count(irrelevant["description_text"])
        assert relevant["description_text"] != irrelevant["description_text"]


def test_offline_and_visible_choice_are_separate_estimands() -> None:
    bundles, decision = build_bundle(SOURCE, DESIGN)
    offline = bundles["block6a_offline_audit.jsonl"]
    visible = bundles["block6a_visible_choice_arm.jsonl"]
    assert all(not row["candidate_list_visible_in_prompt"] for row in offline)
    assert all(row["candidate_list_visible_in_prompt"] for row in visible)
    assert all(row["estimand"] == "candidate_set_identifiability" for row in offline)
    assert all(row["estimand"] == "contextual_choice_set_dependence" for row in visible)
    assert all(row["causal_choice_set_claim_allowed"] is False for row in visible)
    assert len(visible) == 12 * 6
    assert decision["invariant_audit"]["offline_and_visible_choice_arms_separate_files"]


def test_block6b_fails_closed_for_missing_relation_and_compound_examples() -> None:
    bundles, decision = build_bundle(SOURCE, DESIGN)
    rows = bundles["block6b_demo_position.jsonl"]
    assert len(rows) == 12 * len(DEMO_BANKS) * len(POSITIONS) == 180
    unsupported = {
        "surface_similar_source_relation_mismatched",
        "source_relation_matched_compound_same_primitive_coverage",
    }
    for row in rows:
        assert row["cell_status"] == "pending_not_scoring_authorized"
        assert row["scoring_authorized"] is False
        if row["demonstration_bank"] in unsupported:
            assert row["prompt"] is None
            assert row["prompt_sha256"] is None
            assert row["pending_reasons"]
    assert decision["block6b_source_coverage"]["full_6B_ready"] is False
    assert decision["counts"]["block6b_fail_closed_rows_without_prompt"] == 72


def test_position_renderer_moves_only_the_bank_order_and_keeps_query_last() -> None:
    bundles, _ = build_bundle(SOURCE, DESIGN)
    rows = [
        row
        for row in bundles["block6b_demo_position.jsonl"]
        if row["demonstration_bank"] == "source_relation_matched_structurally_repeated"
    ]
    by_world: dict[str, list[dict]] = {}
    for row in rows:
        by_world.setdefault(row["world_id"], []).append(row)
    for family in by_world.values():
        assert {row["position"] for row in family} == set(POSITIONS)
        assert len({row["position_content_multiset_sha256"] for row in family}) == 1
        assert len({row["token_budget_metadata"]["whitespace_tokens"] for row in family}) == 1
        assert all(row["prompt"].endswith("Answer:") for row in family)


def test_written_bundle_validates_and_mutation_is_detected(tmp_path: Path) -> None:
    output = tmp_path / "bundle"
    emit_bundle(SOURCE, DESIGN, output)
    assert validate_bundle(output) == []

    path = output / "block6a_offline_audit.jsonl"
    rows = read_jsonl(path)
    rows[0] = copy.deepcopy(rows[0])
    rows[0]["correct_candidate_string"] = "not-the-frozen-answer"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    errors = validate_bundle(output)
    assert any("file hash mismatch" in error for error in errors)
    assert any("correct identity or string changed" in error for error in errors)


def test_bundle_never_claims_preregistration_or_model_execution() -> None:
    _, decision = build_bundle(SOURCE, DESIGN)
    assert decision["is_external_preregistration"] is False
    assert decision["model_execution_performed"] is False
    assert decision["scoring_authorized"] is False
    assert decision["split_audit"]["heldout_transfer_claim_allowed"] is False
    assert decision["token_budget_audit"]["exact_token_budget_gate_passed"] is False
