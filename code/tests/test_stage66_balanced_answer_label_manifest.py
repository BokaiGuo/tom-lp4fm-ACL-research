import json

from scripts.build_stage66_balanced_answer_label_manifest import (
    ROLES,
    TOKENS,
    relabel_row,
    replace_words,
    rotation_mapping,
)
from scripts.build_stage66_balanced_answer_label_audit import holm_adjust


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return text.split()


def base_row():
    target = (
        "Noah put the shell in the case. Sophia moved it to the closet. "
        "Ethan heard vase. The locker was empty.\nAnswer:"
    )
    prompt = "Instruction\n\n" + target
    return {
        "stimulus_id": "s",
        "parent_stimulus_id": "p",
        "prompt": prompt,
        "target_block": target,
        "description_text": "Instruction",
        "candidate_answers_json": json.dumps(
            {
                "queried_belief": "case",
                "reality": "closet",
                "other_agent": "vase",
                "object_distractor": "locker",
            }
        ),
        "belief_answer": "case",
        "reality_answer": "closet",
        "foil_answer": "closet",
        "other_agent_answer": "vase",
        "distractor_answer": "locker",
        "instruction_target_answer": "vase",
        "source": "case",
        "target": "closet",
        "distractor_source": "",
        "distractor_target": "",
        "story_event_manifest_json": json.dumps(
            {"source": "case", "target": "closet", "events": ["heard vase"]}
        ),
        "context_target_tokens": len(prompt.split()),
    }


def test_rotation_is_bijection_and_covers_every_token():
    for source in TOKENS:
        assert {rotation_mapping(i)[source] for i in range(len(TOKENS))} == set(TOKENS)
    for i in range(len(TOKENS)):
        mapping = rotation_mapping(i)
        assert set(mapping) == set(TOKENS)
        assert set(mapping.values()) == set(TOKENS)


def test_replace_words_is_simultaneous_not_cascading():
    assert replace_words("case bin case", {"case": "bin", "bin": "vase"}) == "bin vase bin"


def test_holm_adjust_is_monotone_in_ordered_p_values():
    adjusted = holm_adjust({"a": 0.01, "b": 0.02, "c": 0.5})
    assert adjusted == {"a": 0.03, "b": 0.04, "c": 0.5}


def test_relabel_row_updates_roles_and_keeps_source_row_immutable():
    row = base_row()
    original = json.loads(json.dumps(row))
    outputs = [relabel_row(row, rotation, FakeTokenizer()) for rotation in range(8)]
    assert row == original
    for role in ROLES:
        assert {
            json.loads(output["candidate_answers_json"])[role] for output in outputs
        } == set(TOKENS)
    assert all(output["context_length_hit"] for output in outputs)
    assert all(output["token_positions_json"] == "" for output in outputs)
    assert len({output["stimulus_id"] for output in outputs}) == 8
