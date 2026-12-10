from __future__ import annotations

import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.build_acl2027_fresh_controlled_corpus import (
    CANDIDATE_ROLES,
    SPLIT_SIZES,
    TOPOLOGIES,
    digest_json,
    digest_text,
    read_jsonl,
    sha256,
)
from scripts.build_acl2027_fu_zheng_fresh_block6a import (
    ARTIFACT_STATUS,
    BUILD_ID,
    CONTEXT_SUPPORT_LEVELS,
    REPRESENTATIONS,
    TASK_DESCRIPTIONS,
    event_manifest,
    render_world,
    select_balanced_subsets,
    semantic_atoms,
    source_anchor_by_world,
)
from scripts.validate_acl2027_fu_zheng_fresh_block6a import validate_bundle


SOURCE_DIR = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120"
BUNDLE_DIR = REPO / "runs/acl2027_fu_zheng_fresh_block6a_draft_20261120"


def _bundle_rows() -> tuple[list[dict], list[dict], list[dict]]:
    return (
        read_jsonl(BUNDLE_DIR / "block6a_main.jsonl"),
        read_jsonl(BUNDLE_DIR / "block6a_no_description_sentinel.jsonl"),
        read_jsonl(BUNDLE_DIR / "block6a_context_support.jsonl"),
    )


def test_bundle_files_and_frozen_hashes() -> None:
    decision = json.loads((BUNDLE_DIR / "manifest_decision.json").read_text(encoding="utf-8"))
    assert decision["build_id"] == BUILD_ID
    assert decision["artifact_status"] == ARTIFACT_STATUS
    assert decision["claim_eligible"] is False
    assert decision["scoring_authorized"] is False
    assert decision["model_execution_performed"] is False
    assert decision["model_weights_loaded"] is False
    assert decision["external_preregistration"] is False
    assert decision["parameter_updates"] == 0
    for name, spec in decision["outputs"].items():
        path = BUNDLE_DIR / name
        assert path.is_file()
        assert sha256(path) == spec["sha256"]


def test_full_factorial_counts_and_original_split_preserved() -> None:
    main, sentinel, context = _bundle_rows()
    assert len(main) == 3240
    assert len(sentinel) == 72
    assert len(context) == 1296
    assert len({row["world_id"] for row in main}) == 360
    assert Counter(row["split"] for row in main) == {
        split: size * len(REPRESENTATIONS) * len(TASK_DESCRIPTIONS)
        for split, size in SPLIT_SIZES.items()
    }
    by_world: dict[str, list[dict]] = defaultdict(list)
    for row in main:
        by_world[row["world_id"]].append(row)
    expected = {(representation, description) for representation in REPRESENTATIONS for description in TASK_DESCRIPTIONS}
    assert all(
        {(row["representation"], row["task_description"]) for row in rows} == expected
        and {row["context_support"] for row in rows} == {0}
        for rows in by_world.values()
    )


def test_bounded_subsets_are_balanced_disjoint_and_deterministic() -> None:
    worlds = read_jsonl(SOURCE_DIR / "world_split_manifest.jsonl")
    selected = select_balanced_subsets(worlds)
    frozen = json.loads((BUNDLE_DIR / "subset_manifest.json").read_text(encoding="utf-8"))
    assert selected == frozen["subsets"]
    sentinel = set(selected["no_description_sentinel"])
    context = set(selected["context_support"])
    assert len(sentinel) == 24
    assert len(context) == 36
    assert sentinel.isdisjoint(context)
    world_by_id = {world["world_id"]: world for world in worlds}
    assert Counter((world_by_id[world_id]["split"], world_by_id[world_id]["topology"]) for world_id in sentinel) == {
        (split, topology): 2 for split in SPLIT_SIZES for topology in TOPOLOGIES
    }
    assert Counter((world_by_id[world_id]["split"], world_by_id[world_id]["topology"]) for world_id in context) == {
        (split, topology): 3 for split in SPLIT_SIZES for topology in TOPOLOGIES
    }


def test_context_demonstrations_are_nested_same_split_and_target_disjoint() -> None:
    _, _, context = _bundle_rows()
    subset = json.loads((BUNDLE_DIR / "subset_manifest.json").read_text(encoding="utf-8"))
    world_by_id = {
        world["world_id"]: world
        for world in read_jsonl(SOURCE_DIR / "world_split_manifest.jsonl")
    }
    context_targets = set(subset["subsets"]["context_support"])
    banks = subset["context_demo_policy"]["ordered_demo_world_ids"]
    for target_id, bank in banks.items():
        assert len(bank) == 4
        assert len(set(bank)) == 4
        assert not (set(bank) & context_targets)
        assert all(world_by_id[demo_id]["split"] == world_by_id[target_id]["split"] for demo_id in bank)
    for row in context:
        assert row["context_support"] in CONTEXT_SUPPORT_LEVELS
        assert row["demonstration_world_ids"] == banks[row["world_id"]][: row["context_support"]]
        assert row["world_id"] not in row["demonstration_world_ids"]


def test_structural_semantics_query_candidates_and_correct_answer_are_invariant() -> None:
    main, sentinel, context = _bundle_rows()
    source_worlds = read_jsonl(SOURCE_DIR / "world_split_manifest.jsonl")
    source_corpus = read_jsonl(SOURCE_DIR / "fresh_controlled_corpus.jsonl")
    world_by_id = {world["world_id"]: world for world in source_worlds}
    anchors = source_anchor_by_world(source_corpus)
    for row in main + sentinel + context:
        world = world_by_id[row["world_id"]]
        manifest = event_manifest(world)
        atoms = semantic_atoms(manifest)
        assert row["query"] == anchors[row["world_id"]]["source_query"]
        assert row["candidate_answers"] == world["candidate_answers"]
        assert row["candidate_identity_sha256"] == world["candidate_identity_sha256"]
        assert row["correct_candidate_string"] == world["correct_candidate_string"]
        assert row["semantic_event_manifest"] == manifest
        assert row["semantic_event_manifest_sha256"] == digest_json(manifest)
        assert row["semantic_atoms"] == atoms
        assert row["semantic_atoms_sha256"] == digest_json(atoms)
        assert row["prompt_sha256"] == digest_text(row["prompt"])


def test_each_representation_realizes_all_candidate_strings() -> None:
    world = read_jsonl(SOURCE_DIR / "world_split_manifest.jsonl")[0]
    manifest = event_manifest(world)
    renderings = {representation: render_world(manifest, representation) for representation in REPRESENTATIONS}
    assert len(set(renderings.values())) == len(REPRESENTATIONS)
    for text in renderings.values():
        assert all(candidate in text for candidate in world["candidate_answers"].values())


def test_all_rendered_rows_pass_frozen_budget_and_boundary_audits() -> None:
    main, sentinel, context = _bundle_rows()
    for row in main + sentinel + context:
        assert row["candidate_boundary_pass_all_four"] is True
        assert row["candidate_boundary_errors"] == []
        assert len(row["tokenization_by_model"]) == 4
        assert all(meta["equal_candidate_lengths"] for meta in row["tokenization_by_model"].values())
        if row["task_description"] in {"source_complete_operational", "token_matched_irrelevant"}:
            assert row["exact_token_budget_match_all_four"] is True
            assert set(row["prompt_token_budget_delta_from_source_complete"].values()) == {0}
        else:
            assert row["exact_token_budget_match_all_four"] is None
        assert row["row_scoring_eligible_after_future_authorization"] is True


def test_validator_passes_without_reloading_tokenizers() -> None:
    result = validate_bundle(REPO, BUNDLE_DIR, recompute_tokenization=False)
    assert result["decision"] == "PASS", result["errors"][:10]
    assert result["counts"]["total_rows"] == 4608


def test_validator_fails_closed_on_declared_hash_tamper(tmp_path: Path) -> None:
    for name in (
        "block6a_main.jsonl",
        "block6a_no_description_sentinel.jsonl",
        "block6a_context_support.jsonl",
    ):
        os.link(BUNDLE_DIR / name, tmp_path / name)
    for name in ("subset_manifest.json", "notes.txt", "manifest_decision.json"):
        shutil.copy2(BUNDLE_DIR / name, tmp_path / name)
    decision_path = tmp_path / "manifest_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["outputs"]["block6a_main.jsonl"]["sha256"] = "0" * 64
    decision_path.write_text(json.dumps(decision, sort_keys=True) + "\n", encoding="utf-8")
    result = validate_bundle(REPO, tmp_path, recompute_tokenization=False)
    assert result["decision"] == "FAIL"
    assert any("block6a_main.jsonl: SHA-256 mismatch" in error for error in result["errors"])


def test_no_candidate_role_or_correct_identity_drift() -> None:
    main, sentinel, context = _bundle_rows()
    for row in main + sentinel + context:
        assert set(row["candidate_answers"]) == set(CANDIDATE_ROLES)
        assert len(set(row["candidate_answers"].values())) == 4
        assert row["correct_candidate_role"] == "queried_belief"
        assert row["correct_candidate_string"] == row["candidate_answers"]["queried_belief"]

