from __future__ import annotations

import csv
import json
from pathlib import Path

from transformers import AutoTokenizer

from argparse import Namespace

import pytest

from scripts.score_sequence_logprobs import (
    TOKENIZATION_CONTRACT,
    joint_candidate_ids,
    reconciled_token_count_metadata,
    validate_resume_rows,
)
from scripts.reconcile_sequence_score_token_counts import (
    METADATA_CONTRACT,
    reconcile_row,
)


ROOT = Path(__file__).resolve().parents[1]


def test_phi_joint_boundary_drops_spurious_isolated_space_token() -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "runs/coling2027_frozen_model_panel_20261008/phi35_model",
        local_files_only=True,
        use_fast=True,
    )
    with (
        ROOT
        / "runs/coling2027_fresh_bridge_replication_20261009/"
        "phi35_bf16_complete_sequence_scores.csv"
    ).open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    candidates = json.loads(row["candidate_answers_json"])
    for candidate in candidates.values():
        _, joint_suffix = joint_candidate_ids(tokenizer, row["prompt"], candidate)
        isolated_suffix = tokenizer.encode(" " + candidate, add_special_tokens=False)
        assert len(joint_suffix) == 2
        assert len(isolated_suffix) == 3
        assert joint_suffix != isolated_suffix


class RetokenizingTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1, 2] if text == "prompt" else [1, 9, 3]


def test_joint_boundary_fails_closed_on_prompt_retokenization() -> None:
    try:
        joint_candidate_ids(RetokenizingTokenizer(), "prompt", "answer")
    except ValueError as error:
        assert "retokenizes" in str(error)
    else:
        raise AssertionError("expected retokenization to fail closed")


def test_resume_rejects_legacy_tokenization_contract() -> None:
    source = {
        "stimulus_id": "s1",
        "prompt": "Answer:",
        "candidate_answers_json": '{"queried_belief": "blue box"}',
    }
    args = Namespace(
        expected_input_sha256="manifest-hash",
        dtype="bfloat16",
        model="model-path",
    )
    legacy = {
        "stimulus_id": "s1",
        "scoring_tokenization_contract": "isolated_suffix_v1",
        "scoring_dtype": "bfloat16",
        "scoring_manifest_sha256": "manifest-hash",
        "model": "model-path",
        "evaluation_prompt_sha256": "wrong",
        "candidate_answers_json": source["candidate_answers_json"],
    }
    with pytest.raises(ValueError, match="resume contract mismatch"):
        validate_resume_rows([legacy], {"s1": source}, args)


def test_resume_accepts_complete_v2_contract() -> None:
    import hashlib

    source = {
        "stimulus_id": "s1",
        "prompt": "Answer:",
        "candidate_answers_json": '{"queried_belief": "blue box"}',
    }
    args = Namespace(
        expected_input_sha256="manifest-hash",
        dtype="bfloat16",
        model="model-path",
    )
    row = {
        "stimulus_id": "s1",
        "scoring_tokenization_contract": TOKENIZATION_CONTRACT,
        "scoring_dtype": "bfloat16",
        "scoring_manifest_sha256": "manifest-hash",
        "model": "model-path",
        "evaluation_prompt_sha256": hashlib.sha256(b"Answer:").hexdigest(),
        "candidate_answers_json": source["candidate_answers_json"],
    }
    validate_resume_rows([row], {"s1": source}, args)


def test_scored_token_counts_replace_isolated_manifest_counts() -> None:
    source = {
        "candidate_sequence_token_counts_json": json.dumps(
            {kind: 3 for kind in ("queried_belief", "reality", "other_agent", "object_distractor")}
        ),
        "belief_answer": "blue box",
        "belief_answer_token_count": "3",
        "reality_answer": "red box",
        "reality_answer_token_count": "3",
        "other_agent_answer": "green box",
        "other_agent_answer_token_count": "3",
        "distractor_answer": "gray box",
        "distractor_answer_token_count": "3",
    }
    candidates = {
        "queried_belief": "blue box",
        "reality": "red box",
        "other_agent": "green box",
        "object_distractor": "gray box",
    }
    answer_ids = {kind: [10, 11] for kind in candidates}

    metadata = reconciled_token_count_metadata(source, candidates, answer_ids)

    assert set(json.loads(metadata["candidate_sequence_token_counts_json"]).values()) == {2}
    assert set(
        json.loads(metadata["source_candidate_sequence_token_counts_json"]).values()
    ) == {3}
    assert metadata["scored_candidate_token_count"] == 2
    assert metadata["belief_answer_token_count"] == 2
    assert metadata["distractor_answer_token_count"] == 2


def test_metadata_migration_preserves_scores_and_reconciles_counts() -> None:
    candidates = {
        "queried_belief": "blue box",
        "reality": "red box",
        "other_agent": "green box",
        "object_distractor": "gray box",
    }
    row = {
        "stimulus_id": "s1",
        "scoring_tokenization_contract": TOKENIZATION_CONTRACT,
        "candidate_answers_json": json.dumps(candidates, sort_keys=True),
        "candidate_token_ids_json": json.dumps(
            {kind: [10, 11] for kind in candidates}, sort_keys=True
        ),
        "candidate_token_logprobs_json": json.dumps(
            {kind: [-1.0, -0.5] for kind in candidates}, sort_keys=True
        ),
        "candidate_sequence_token_counts_json": json.dumps(
            {kind: 3 for kind in candidates}, sort_keys=True
        ),
        "belief_answer": "blue box",
        "belief_answer_token_count": "3",
        "belief_logprob": "-1.5",
        "predicted_source_kind": "queried_belief",
    }

    migrated = reconcile_row(row, "source-hash")

    assert migrated["belief_logprob"] == row["belief_logprob"]
    assert migrated["predicted_source_kind"] == row["predicted_source_kind"]
    assert set(
        json.loads(migrated["candidate_sequence_token_counts_json"]).values()
    ) == {2}
    assert migrated["token_count_metadata_contract"] == METADATA_CONTRACT
    assert migrated["token_count_metadata_source_sha256"] == "source-hash"
