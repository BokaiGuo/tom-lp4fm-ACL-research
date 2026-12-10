from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_acl2027_dual_interface_candidate_banks.py"
OUTPUT = (
    ROOT
    / "results"
    / "acl2027"
    / "dual_interface_candidate_bank_feasibility_20261120"
    / "feasibility_audit.json"
)
SPEC = importlib.util.spec_from_file_location("acl2027_dual_bank_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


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
        assert date_string == MODULE.FROZEN_CHAT_DATE
        assert return_tensors is None
        prompt = messages[0]["content"]
        if add_generation_prompt:
            rendered = f"<USER>{prompt}<ASSISTANT>"
        else:
            assert len(messages) == 2
            rendered = f"<USER>{prompt}<ASSISTANT> {messages[1]['content']}<END>"
        return self.encode(rendered) if tokenize else rendered


def _representative(
    family: str, prompt: str, rank: str, index: int
) -> dict[str, Any]:
    return {
        "selection_rank": rank,
        "template_family": family,
        "cell_id": f"cell-{index}",
        "world_id": f"world-{index}",
        "fractional_run": index,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


def test_official_boundary_is_derived_from_exact_template() -> None:
    tokenizer = CharacterTokenizer()
    boundary = MODULE.render_boundary(tokenizer, "Question? Answer:", "official_chat_template")
    assert boundary.rendered_text == "<USER>Question? Answer:<ASSISTANT>"
    assert boundary.candidate_separator == " "
    assert boundary.token_ids == tuple(tokenizer.encode(boundary.rendered_text))
    assert boundary.template_sha256 == hashlib.sha256(
        tokenizer.chat_template.encode()
    ).hexdigest()


def test_missing_official_template_fails_closed() -> None:
    tokenizer = CharacterTokenizer()
    tokenizer.chat_template = None
    with pytest.raises(MODULE.FeasibilityAuditError, match="no official chat template"):
        MODULE.render_boundary(tokenizer, "Question? Answer:", "official_chat_template")


def test_raw_prefix_retokenization_fails_closed() -> None:
    class RetokenizingTokenizer(CharacterTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            values = super().encode(text, add_special_tokens=add_special_tokens)
            if text.endswith(" red room"):
                values[len("Question? Answer:") - 1] += 1000
            return values

    tokenizer = RetokenizingTokenizer()
    boundary = MODULE.render_boundary(tokenizer, "Question? Answer:", "raw_causal")
    with pytest.raises(MODULE.FeasibilityAuditError, match="retokenizes"):
        MODULE.candidate_suffixes(
            tokenizer,
            boundary,
            ["red room"],
            "no_terminator",
            batch_size=2,
        )


def test_signature_grouping_counts_only_stable_phrases() -> None:
    phrases = ["aa", "bb", "cc", "dd", "e", "f", "g", "h"]
    representatives = [
        _representative("family", "FIRST Answer:", "first", 1),
        _representative("family", "LAST Answer:", "last", 2),
    ]
    tokenizers = {f"model-{index}": CharacterTokenizer() for index in range(4)}
    current = [("aa", "bb", "cc", "dd"), ("e", "f", "g", "h")]
    original = copy.deepcopy(MODULE.SPLIT_REQUIREMENTS)
    MODULE.SPLIT_REQUIREMENTS["discovery"] = {
        "unique_phrases": 8,
        "quadruples": 2,
    }
    try:
        result = MODULE.audit_split(
            "discovery",
            phrases,
            representatives,
            tokenizers,
            current,
            batch_size=4,
        )
    finally:
        MODULE.SPLIT_REQUIREMENTS.clear()
        MODULE.SPLIT_REQUIREMENTS.update(original)
    assert result["signature_dimension_count"] == 16
    assert result["stable_signature_phrases"] == 8
    assert result["unstable_signature_phrases"] == 0
    assert result["available_quadruples"] == 2
    assert result["available_usable_unique_phrases"] == 8
    assert result["capacity_requirement_passed"] is True
    assert result["current_bank"]["all_current_quadruples_compatible"] is True
    assert result["current_bank"]["dual_interface_compatibility_rate"] == 1.0
    assert all(
        group["phrases"]
        and MODULE.digest_json(group["phrases"]) == group["phrase_members_sha256"]
        for group in result["signature_groups"]
    )


def test_prompt_dependent_length_signature_is_excluded_from_capacity() -> None:
    class PromptSensitiveTokenizer(CharacterTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            values = super().encode(text, add_special_tokens=add_special_tokens)
            if "LAST" in text and (text.endswith(" aa") or text.endswith(" aa\n")):
                values.append(9000)
            return values

    phrases = ["aa", "bb", "cc", "dd"]
    representatives = [
        _representative("family", "FIRST Answer:", "first", 1),
        _representative("family", "LAST Answer:", "last", 2),
    ]
    tokenizers = {f"model-{index}": PromptSensitiveTokenizer() for index in range(4)}
    original = copy.deepcopy(MODULE.SPLIT_REQUIREMENTS)
    MODULE.SPLIT_REQUIREMENTS["discovery"] = {
        "unique_phrases": 4,
        "quadruples": 1,
    }
    try:
        result = MODULE.audit_split(
            "discovery",
            phrases,
            representatives,
            tokenizers,
            [("aa", "bb", "cc", "dd")],
            batch_size=4,
        )
    finally:
        MODULE.SPLIT_REQUIREMENTS.clear()
        MODULE.SPLIT_REQUIREMENTS.update(original)
    assert result["unstable_signature_phrases"] == 1
    assert result["stable_signature_phrases"] == 3
    assert result["available_quadruples"] == 0
    assert result["capacity_requirement_passed"] is False
    assert result["current_bank"]["all_current_quadruples_compatible"] is False


def test_representative_selection_uses_two_exact_prompts_per_family() -> None:
    rows: list[dict[str, Any]] = []
    index = 0
    for split, families in MODULE.TEMPLATE_FAMILIES.items():
        for family in families:
            for fractional_run in (1, 2, 3):
                index += 1
                prompt = f"{split}/{family}/{fractional_run} Answer:"
                rows.append(
                    {
                        "split": split,
                        "template_family": family,
                        "world_id": f"world-{index:03d}",
                        "fractional_run": fractional_run,
                        "cell_id": f"cell-{index:03d}",
                        "prompt": prompt,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    }
                )
    selected = MODULE.select_representative_prompts(rows)
    assert {split: len(values) for split, values in selected.items()} == {
        "discovery": 8,
        "validation": 8,
        "locked_test": 8,
    }
    for values in selected.values():
        assert {row["selection_rank"] for row in values} == {"first", "last"}


def test_shipped_output_is_tokenizer_only_and_source_hashes_are_current() -> None:
    if not OUTPUT.is_file():
        pytest.skip("Tokenizer-only feasibility audit has not been materialized yet")
    payload = json.loads(OUTPUT.read_text())
    assert payload["schema_version"] == MODULE.SCHEMA_VERSION
    assert payload["claim_eligible"] is False
    assert payload["scientific_gate_verdict"] is None
    assert payload["model_weights_loaded"] is False
    assert payload["model_inference_performed"] is False
    assert payload["training_performed"] is False
    assert payload["parameter_updates_performed"] is False
    assert payload["method"]["signature_dimension_count"] == 16
    assert payload["summary"]["hard_failure_count"] == 0
    for record in payload["source_inputs"].values():
        path = ROOT / record["path"]
        assert path.is_file()
        assert MODULE.sha256(path) == record["sha256"]
    for split, requirement in MODULE.SPLIT_REQUIREMENTS.items():
        result = payload["split_results"][split]
        assert result["required"] == requirement
        assert result["representative_prompt_count"] == 8
        assert result["template_family_count"] == 4
        assert result["available_usable_unique_phrases"] == (
            result["available_quadruples"] * MODULE.QUADRUPLE_SIZE
        )


def test_output_writer_is_byte_deterministic(tmp_path: Path) -> None:
    payload = {"z": [2, 1], "a": {"unicode": "短语"}}
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    MODULE.atomic_write_json(first, payload)
    MODULE.atomic_write_json(second, payload)
    assert first.read_bytes() == second.read_bytes()

