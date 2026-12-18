from __future__ import annotations

import json

from scripts.build_natural_candidate_scoring_manifest import INTERFACES, build_rows, human_gate_passed
from scripts.run_natural_candidate_audit import answer_ids


class Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        count = len(text.split()) + int(text.endswith("\n"))
        return list(range(count))


def test_nested_interfaces_hide_candidates_from_prompt() -> None:
    rows = build_rows([{
        "item_id": "i1", "dataset": "OpenToM", "cluster_id": "c1",
        "context": "A story.", "question": "Where?", "queried_belief": "old box",
        "reality": "new box", "other_source": "red shelf", "generic_plausible": "blue desk",
    }])
    assert len(rows) == len(INTERFACES)
    assert {row["interface"] for row in rows} == set(INTERFACES)
    assert all("old box" not in row["prompt"] for row in rows)
    full = next(row for row in rows if row["interface"] == "full_audit")
    assert set(json.loads(full["candidate_answers_json"])) == set(INTERFACES["full_audit"])


def test_answer_sequence_contains_terminator_token() -> None:
    assert len(answer_ids(Tokenizer(), "old box")) == 3


def test_adjudication_must_match_human_gate_and_list_all_checks(tmp_path):
    import json

    from scripts.adjudicate_natural_candidate_annotations import ADJUDICATION_GATES
    from scripts.build_natural_candidate_scoring_manifest import adjudication_passed, sha256

    candidates, human_gate, decision = (
        tmp_path / filename for filename in ("candidates.csv", "human.json", "decision.json")
    )
    candidates.write_text("synthetic candidate fixture")
    human_gate.write_text("synthetic audit fixture")
    record = {
        "decision": "natural_candidate_adjudication_pass",
        "model_scoring_authorized": True,
        "adjudicated_candidates_sha256": sha256(candidates),
        "human_gate_sha256": sha256(human_gate),
    }
    for gates in ({}, {"unrecognized_check": True},
                  dict.fromkeys(ADJUDICATION_GATES, "true")):
        decision.write_text(json.dumps(dict(record, gates=gates)))
        assert not adjudication_passed(decision, candidates, human_gate)
    decision.write_text(json.dumps(dict(record, gates=dict.fromkeys(ADJUDICATION_GATES, True))))
    assert adjudication_passed(decision, candidates, human_gate)
    human_gate.write_text("unrelated audit fixture")
    assert not adjudication_passed(decision, candidates, human_gate)


def test_resume_checks_model_identity_and_protocol(tmp_path):
    import pytest

    from scripts.run_natural_candidate_audit import resume_rows, write_csv

    source = [dict(score_id="1", candidate_roles_json='["queried_belief"]', prompt="fixed")]
    identity = dict(model_id="first", manifest_sha256="hash", row_batch_size=1)
    stored = {**source[0], **identity}
    for field in ("primary_sequence_logprobs_json", "mean_token_logprobs_json",
                  "contextual_calibrated_logprobs_json"):
        stored[field] = '{"queried_belief": -1}'
    path = tmp_path / "scores.csv"
    write_csv(path, [stored])
    assert resume_rows(path, source, identity, True)[0]["score_id"] == "1"
    with pytest.raises(FileExistsError):
        resume_rows(path, source, identity, False)
    with pytest.raises(ValueError, match="differs"):
        resume_rows(path, source, dict(identity, model_id="second"), True)
    with pytest.raises(ValueError, match="differs"):
        resume_rows(path, [dict(source[0], prompt="changed")], identity, True)
    write_csv(path, [stored, stored])
    with pytest.raises(ValueError, match="Duplicate"):
        resume_rows(path, source, identity, True)
