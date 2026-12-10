from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_acl2027_dual_interface_balanced_corpus as build  # noqa: E402
from scripts import build_acl2027_fresh_controlled_corpus as primary  # noqa: E402
from scripts.validate_acl2027_dual_interface_balanced_corpus import (  # noqa: E402
    validate_bundle,
)


BUNDLE = ROOT / "runs/acl2027_dual_interface_balanced_corpus_draft_20261120"
FEASIBILITY = (
    ROOT
    / "results"
    / "acl2027"
    / "dual_interface_candidate_bank_feasibility_20261120"
    / "feasibility_audit.json"
)
SOURCE_BUNDLE = ROOT / "runs/acl2027_fresh_controlled_corpus_draft_20261120"


class FakeBatch(dict):
    @property
    def input_ids(self) -> Any:
        return self["input_ids"]


class CharacterTokenizer:
    chat_template = "fake-official-template"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) + 1 for character in text]

    def __call__(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool,
        padding: bool,
        truncation: bool,
        return_attention_mask: bool,
        return_token_type_ids: bool,
    ) -> FakeBatch:
        assert add_special_tokens is False
        assert padding is False
        assert truncation is False
        assert return_attention_mask is False
        assert return_token_type_ids is False
        return FakeBatch(input_ids=[self.encode(text) for text in texts])

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_tensors: Any = None,
        tools: Any = None,
        date_string: str | None = None,
    ) -> str | list[int]:
        assert tools is None
        assert date_string == build.dual.FROZEN_CHAT_DATE
        assert return_tensors is None
        prompt = messages[0]["content"]
        if add_generation_prompt:
            rendered = f"<USER>{prompt}<ASSISTANT>"
        else:
            rendered = f"<USER>{prompt}<ASSISTANT> {messages[1]['content']}<END>"
        return self.encode(rendered) if tokenize else rendered


def _actual_feasibility() -> dict[str, Any]:
    return json.loads(FEASIBILITY.read_text(encoding="utf-8"))


def test_allocation_is_deterministic_unique_and_has_required_capacity() -> None:
    feasibility = _actual_feasibility()
    expected_capacity = {"discovery": 384, "validation": 375, "locked_test": 379}
    for split, count in primary.SPLIT_SIZES.items():
        first, first_map, first_audit = build.allocate_dual_interface_quadruples(
            split, feasibility, count
        )
        second, second_map, second_audit = build.allocate_dual_interface_quadruples(
            split, feasibility, count
        )
        assert first == second
        assert first_map == second_map
        assert first_audit == second_audit
        assert len(first) == count
        assert first_audit["available_quadruples"] == expected_capacity[split]
        assert first_audit["unused_compatible_quadruples"] == (
            expected_capacity[split] - count
        )
        phrases = [phrase for group in first for phrase in group]
        assert len(phrases) == len(set(phrases)) == 4 * count
        assert all(len(first_map[group]) == 16 for group in first)


def test_allocator_fails_closed_when_capacity_is_insufficient() -> None:
    feasibility = _actual_feasibility()
    with pytest.raises(build.DualInterfaceCorpusError, match="no output is licensed"):
        build.allocate_dual_interface_quadruples("discovery", feasibility, 10_000)


def test_exact_correct_string_allocator_achieves_the_provable_354_of_360_bound() -> None:
    feasibility = _actual_feasibility()
    source_worlds = build.read_jsonl(SOURCE_BUNDLE / "world_split_manifest.jsonl")
    expected = {
        "discovery": (120, []),
        "validation": (59, ["ACL27-V-044"]),
        "locked_test": (
            175,
            [
                "ACL27-T-009",
                "ACL27-T-086",
                "ACL27-T-106",
                "ACL27-T-111",
                "ACL27-T-153",
            ],
        ),
    }
    total = 0
    for split in primary.SPLIT_SIZES:
        targets = [
            {
                "world_id": world["world_id"],
                "correct_candidate_string": world["correct_candidate_string"],
            }
            for world in sorted(
                (world for world in source_worlds if world["split"] == split),
                key=lambda world: world["split_index"],
            )
        ]
        groups, signatures, certificate = (
            build.allocate_max_correct_string_preserving_quadruples(
                split, feasibility, targets
            )
        )
        upper_bound, unavoidable_worlds = expected[split]
        assert certificate["exact_correct_string_upper_bound"] == upper_bound
        assert certificate["exact_correct_string_preserved"] == upper_bound
        assert certificate["upper_bound_achieved"] is True
        assert [row["world_id"] for row in certificate["unavoidable_worlds"]] == (
            unavoidable_worlds
        )
        assert all(
            cell["upper_bound_achieved"] is True
            for cell in certificate["signature_cell_certificates"]
        )
        phrases = [phrase for group in groups for phrase in group]
        assert len(phrases) == len(set(phrases)) == 4 * len(targets)
        assert all(len(signatures[group]) == 16 for group in groups)
        total += certificate["exact_correct_string_preserved"]
    assert total == 354


def test_actual_row_metadata_covers_all_sixteen_equal_length_dimensions() -> None:
    tokenizers = {
        analysis_id: CharacterTokenizer() for analysis_id in build.EXPECTED_TOKENIZER_IDS
    }
    candidates = {
        "queried_belief": "aa",
        "reality": "bb",
        "other_agent": "cc",
        "object_distractor": "dd",
    }
    expected = [3, 4, 3, 4] * 4
    metadata, signature = build.row_interface_metadata(
        tokenizers,
        "Question?\n\nAnswer:",
        candidates,
        expected_signature=expected,
    )
    assert signature == expected
    assert set(metadata) == set(build.EXPECTED_TOKENIZER_IDS)
    dimensions = 0
    for model_record in metadata.values():
        assert set(model_record["interfaces"]) == set(build.dual.INTERFACES)
        for interface_record in model_record["interfaces"].values():
            assert set(interface_record["terminations"]) == set(build.dual.TERMINATIONS)
            for termination_record in interface_record["terminations"].values():
                dimensions += 1
                assert set(termination_record["candidate_role_token_counts"]) == set(
                    primary.CANDIDATE_ROLES
                )
                assert termination_record["all_four_candidates_equal_length"] is True
                assert termination_record["all_four_candidate_boundaries_valid"] is True
    assert dimensions == 16


def test_actual_row_metadata_rejects_unequal_candidates_and_signature_drift() -> None:
    tokenizers = {
        analysis_id: CharacterTokenizer() for analysis_id in build.EXPECTED_TOKENIZER_IDS
    }
    unequal = {
        "queried_belief": "aa",
        "reality": "bbb",
        "other_agent": "cc",
        "object_distractor": "dd",
    }
    with pytest.raises(build.DualInterfaceCorpusError, match="unequal candidates"):
        build.row_interface_metadata(
            tokenizers,
            "Question?\n\nAnswer:",
            unequal,
            expected_signature=[3, 4, 3, 4] * 4,
        )
    equal = {role: value for role, value in zip(primary.CANDIDATE_ROLES, ("aa", "bb", "cc", "dd"), strict=True)}
    with pytest.raises(build.DualInterfaceCorpusError, match="signature changed"):
        build.row_interface_metadata(
            tokenizers,
            "Question?\n\nAnswer:",
            equal,
            expected_signature=[99] * 16,
        )


def test_candidate_rotation_and_correct_role_are_deterministic() -> None:
    phrases = ("amber cabinet", "blue locker", "green drawer", "red basket")
    first = build.rotate_candidates("ACL27-D-001", phrases)
    second = build.rotate_candidates("ACL27-D-001", phrases)
    assert first == second
    assert set(first) == set(primary.CANDIDATE_ROLES)
    assert set(first.values()) == set(phrases)
    source = {
        "world_id": "ACL27-D-001",
        "split": "discovery",
        "correct_candidate_string": "old phrase",
    }
    signature = tuple([2, 3, 2, 3] * 4)
    world = build.rebuild_world(source, phrases, signature)
    assert world["correct_candidate_role"] == "queried_belief"
    assert world["correct_candidate_string"] == world["candidate_answers"]["queried_belief"]
    assert world["candidate_interface_signature"] == list(signature)


def test_materialized_bundle_passes_full_tokenizer_recomputation() -> None:
    assert BUNDLE.is_dir(), "run the dual-interface corpus builder before this test"
    result = validate_bundle(ROOT, BUNDLE, recompute_tokenization=True)
    assert result["decision"] == "PASS", result["errors"][:20]
    assert result["counts"] == {
        "worlds": 360,
        "rows": 2880,
        "splits": dict(primary.SPLIT_SIZES),
        "signature_dimensions": 16,
        "tokenizers_recomputed": 4,
        "interface_arms_per_tokenizer": 4,
    }
    assert result["checks"]["all_2880_rows_have_16_equal_valid_dimensions"] is True


def test_materialized_bundle_preserves_source_semantics_queries_and_roles() -> None:
    worlds = build.read_jsonl(BUNDLE / "world_split_manifest.jsonl")
    source_worlds = build.read_jsonl(SOURCE_BUNDLE / "world_split_manifest.jsonl")
    rows = build.read_jsonl(BUNDLE / "dual_interface_balanced_corpus.jsonl")
    source_rows = build.read_jsonl(SOURCE_BUNDLE / "fresh_controlled_corpus.jsonl")
    source_world = {row["world_id"]: row for row in source_worlds}
    source_cell = {row["cell_id"]: row for row in source_rows}
    fields = (
        "split",
        "split_index",
        "template_family",
        "topology",
        "queried_agent",
        "other_agent",
        "moving_agent",
        "target_object",
        "irrelevant_object",
    )
    assert {world["world_id"] for world in worlds} == set(source_world)
    for world in worlds:
        assert all(world[field] == source_world[world["world_id"]][field] for field in fields)
        assert world["correct_candidate_role"] == "queried_belief"
    for row in rows:
        assert build.final_query(row["prompt"]) == build.final_query(
            source_cell[row["cell_id"]]["prompt"]
        )
        assert row["correct_candidate_role"] == "queried_belief"
    decision = json.loads((BUNDLE / "manifest_decision.json").read_text(encoding="utf-8"))
    preservation = decision["source_design_preservation"]
    assert preservation["semantic_answer_preserved_worlds"] == 360
    assert preservation["semantic_answer_preserved_rate"] == 1.0
    assert preservation["exact_correct_string_preserved_worlds"] == 354
    assert preservation["exact_correct_string_preservation_upper_bound"] == 354
    assert preservation[
        "exact_correct_string_preservation_upper_bound_achieved"
    ] is True
    assert preservation["worlds_with_changed_correct_candidate_string"] == {
        "discovery": 0,
        "validation": 1,
        "locked_test": 5,
    }


def test_bundle_explicitly_excludes_model_execution_training_and_output_selection() -> None:
    decision = json.loads((BUNDLE / "manifest_decision.json").read_text(encoding="utf-8"))
    banks = json.loads((BUNDLE / "candidate_phrase_banks.json").read_text(encoding="utf-8"))
    for payload in (decision, banks):
        assert payload["claim_eligible"] is False
        assert payload["scoring_authorized"] is False
        assert payload["model_weights_loaded"] is False
        assert payload["model_execution_performed"] is False
        assert payload["training_performed"] is False
        assert payload["parameter_updates_performed"] is False
        assert payload["selection_uses_model_outputs"] is False


def test_validator_rejects_authorization_tampering_without_copying_large_outputs(
    tmp_path: Path,
) -> None:
    copied = tmp_path / "bundle"
    copied.mkdir()
    for name in (
        "dual_interface_balanced_corpus.jsonl",
        "world_split_manifest.jsonl",
        "candidate_phrase_banks.json",
        "notes.txt",
    ):
        (copied / name).symlink_to(BUNDLE / name)
    decision = json.loads((BUNDLE / "manifest_decision.json").read_text(encoding="utf-8"))
    decision["scoring_authorized"] = True
    (copied / "manifest_decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result = validate_bundle(ROOT, copied, recompute_tokenization=False)
    assert result["decision"] == "FAIL"
    assert "decision scoring_authorized must be false" in result["errors"]


def test_atomic_writer_is_byte_deterministic(tmp_path: Path) -> None:
    payload = {"z": [2, 1], "a": {"unicode": "双接口"}}
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    build.atomic_write_bytes(first, build._bytes_json(payload))
    build.atomic_write_bytes(second, build._bytes_json(copy.deepcopy(payload)))
    assert first.read_bytes() == second.read_bytes()
    assert hashlib.sha256(first.read_bytes()).hexdigest() == hashlib.sha256(
        second.read_bytes()
    ).hexdigest()
