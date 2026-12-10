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
