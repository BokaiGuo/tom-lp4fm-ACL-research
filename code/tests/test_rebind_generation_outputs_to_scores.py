import hashlib

import pytest

from scripts.rebind_generation_outputs_to_scores import CONTRACT, rebind


def row(*, score: str = "-1", prompt: str = "Story\nAnswer:") -> dict[str, str]:
    instruction = "Respond with the location only.\nAnswer:"
    generation_prompt = prompt[: -len("Answer:")].rstrip() + "\n" + instruction
    return {
        "stimulus_id": "s1",
        "crossed_item_id": "w1",
        "prompt": prompt,
        "candidate_answers_json": '{"queried_belief":"A"}',
        "agent_queried": "Amy",
        "agent_other": "Ben",
        "object_name": "book",
        "belief_logprob": score,
        "generation_instruction": instruction,
        "generation_prompt_sha256": hashlib.sha256(
            generation_prompt.encode()
        ).hexdigest(),
        "generation_text": "A",
        "generation_source_sha256": "legacy-score-sha",
    }


def test_rebind_uses_corrected_scores_and_preserves_generation() -> None:
    output = rebind([row(score="-0.1")], [row(score="-9")], "new-sha", "gen-sha")
    assert output[0]["belief_logprob"] == "-0.1"
    assert output[0]["generation_text"] == "A"
    assert output[0]["generation_source_sha256"] == "new-sha"
    assert output[0]["generation_original_source_sha256"] == "legacy-score-sha"
    assert output[0]["generation_original_csv_sha256"] == "gen-sha"
    assert output[0]["generation_rebind_contract"] == CONTRACT


def test_rebind_rejects_prompt_mismatch() -> None:
    with pytest.raises(ValueError, match="mismatch in prompt"):
        rebind([row(prompt="Changed\nAnswer:")], [row()], "new", "old")
