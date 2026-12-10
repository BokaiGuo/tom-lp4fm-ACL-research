from __future__ import annotations

from scripts.run_option_free_generation import render_prompt, user_prompt


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "|".join(message["content"] for message in messages) + "|assistant:"


def test_option_free_prompt_contains_no_candidate_list() -> None:
    row = {
        "context": "A story without options.", "question": "Where will Ava go?",
        "queried_belief": "red room", "reality": "blue room",
        "other_source": "green room", "generic_plausible": "gray room",
    }
    prompt = user_prompt(row)
    assert "red room" not in prompt
    assert "blue room" not in prompt
    rendered = render_prompt(FakeTokenizer(), row)
    assert rendered.endswith("assistant:")
