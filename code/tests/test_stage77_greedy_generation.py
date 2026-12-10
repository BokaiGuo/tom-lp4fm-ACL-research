import pytest

from scripts.run_stage77_greedy_generation import (
    first_answer_segment,
    generation_prompt,
    map_generation,
    normalize_text,
)


CANDIDATES = {
    "queried_belief": "amber case",
    "reality": "silver closet",
    "other_agent": "marble vase",
    "object_distractor": "green locker",
}


def test_normalize_text_handles_case_and_punctuation():
    assert normalize_text('  "Amber CASE."\n') == "amber case"


def test_map_generation_accepts_one_complete_candidate():
    assert map_generation("The amber case.", CANDIDATES) == (
        "queried_belief",
        "mapped_unique",
    )


def test_mapping_uses_first_nonempty_answer_line():
    text = "\n amber case\n\nThe green locker was empty"
    assert first_answer_segment(text) == "amber case"
    assert map_generation(text, CANDIDATES) == ("queried_belief", "mapped_unique")


def test_map_generation_rejects_partial_or_multiple_candidates():
    assert map_generation("amber", CANDIDATES)[1] == "unmapped_no_complete_candidate"
    assert (
        map_generation("amber case, not silver closet", CANDIDATES)[1]
        == "ambiguous_multiple_candidates"
    )


def test_generation_prompt_replaces_only_final_answer_cue():
    result = generation_prompt("Story.\nQuestion: Where?\nAnswer:")
    assert result.endswith("Give only the location. Do not explain.\nAnswer:")
    assert result.startswith("Story.\nQuestion: Where?")


def test_generation_prompt_requires_answer_cue():
    with pytest.raises(ValueError):
        generation_prompt("Story without cue")
