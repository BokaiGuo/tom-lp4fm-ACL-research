from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_acl2027_discovery_interface_diagnostic.py"
CONTRACT = (
    ROOT / "acl2027_workspace" / "discovery_interface_diagnostic_contract_20261120.json"
)
SPEC = importlib.util.spec_from_file_location("acl2027_interface_diagnostic", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CharTokenizer:
    chat_template = "fake-official-template"
    pad_token_id = 0
    eos_token_id = 99

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(char) + 1 for char in text]

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert clean_up_tokenization_spaces is False
        return "".join(
            chr(value - 1)
            for value in token_ids
            if value not in {self.pad_token_id, self.eos_token_id}
        )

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
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        prompt = messages[0]["content"]
        if add_generation_prompt:
            rendered = f"<U>{prompt}<A>"
        else:
            assert len(messages) == 2 and messages[1]["role"] == "assistant"
            rendered = f"<U>{prompt}<A> {messages[1]['content']}<E>"
        return self.encode(rendered) if tokenize else rendered


def _row() -> dict[str, Any]:
    return {
        "cell_id": "cell-1",
        "world_id": "world-1",
        "split": "discovery",
        "fractional_run": 0,
        "prompt": "Question? Answer:",
        "prompt_sha256": "0" * 64,
        "candidate_identity_sha256": "1" * 64,
        "candidate_answers": {
            "queried_belief": "a",
            "reality": "bb",
            "other_agent": "ccc",
            "object_distractor": "dddd",
        },
    }


def test_shipped_contract_and_bundle_are_fail_closed_and_discovery_only() -> None:
    contract = json.loads(CONTRACT.read_text())
    MODULE.validate_contract(contract)
    bundle = MODULE.load_bundle(CONTRACT, ROOT)
    rows, worlds = MODULE.select_rows(bundle, 2)
    assert len(rows) == 16
    assert len(worlds) == 2
    assert {row["split"] for row in rows} == {"discovery"}
    assert worlds == sorted(worlds)
    runner_pin = contract["inputs"]["primary_scorer_runner"]
    assert _sha256(ROOT / runner_pin["path"]) == runner_pin["sha256"]
    assert Path(MODULE.primary.__file__).resolve() == (ROOT / runner_pin["path"]).resolve()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("claim_eligible",), True),
        (("scientific_gate_verdict",), "PASS"),
        (("scope", "split"), "validation"),
        (("scope", "validation_allowed"), True),
        (("scope", "locked_test_allowed"), True),
        (("scope", "gradient_enabled"), True),
        (("scope", "parameter_updates_allowed"), True),
        (("scope", "fine_tuning_allowed"), True),
        (("scope", "fixture"), True),
        (("generation", "do_sample"), True),
        (("generation", "max_new_tokens"), 17),
    ],
)
def test_contract_rejects_claim_training_or_non_discovery_mutations(
    path: tuple[str, ...], value: Any
) -> None:
    contract = json.loads(CONTRACT.read_text())
    target = contract
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(MODULE.DiagnosticValidationError):
        MODULE.validate_contract(contract)


def test_request_requires_positive_limit_and_explicit_smoke_acknowledgement() -> None:
    with pytest.raises(MODULE.DiagnosticValidationError):
        MODULE.validate_request(0, False, "preflight")
    with pytest.raises(MODULE.DiagnosticAuthorizationError):
        MODULE.validate_request(1, False, "engineering_smoke")
    with pytest.raises(MODULE.DiagnosticValidationError):
        MODULE.validate_request(1, True, "preflight")
    MODULE.validate_request(1, True, "engineering_smoke")


def test_contract_and_execution_fix_batch_shape_for_interface_isolation() -> None:
    contract = json.loads(CONTRACT.read_text())
    assert contract["execution"]["microbatch_size"] == 1
    assert contract["execution"]["batch_shape_adaptation_allowed"] is False
    changed = copy.deepcopy(contract)
    changed["execution"]["microbatch_size"] = 2
    with pytest.raises(MODULE.DiagnosticValidationError):
        MODULE.validate_contract(changed)


def test_official_template_uses_frozen_kwargs_and_derived_assistant_boundary() -> None:
    tokenizer = CharTokenizer()
    prefix = MODULE.interface_prefix(tokenizer, "Question?", "official_chat_template")
    assert prefix.rendered_text == "<U>Question?<A>"
    assert prefix.assistant_delta == " "
    assert prefix.assistant_postfix == "<E>"
    assert prefix.token_ids == tokenizer.encode(prefix.rendered_text)
    suffix = MODULE.candidate_suffix_ids(
        tokenizer, prefix, "answer", "newline_terminator"
    )
    assert suffix == tokenizer.encode(" answer\n")
    assert all(call["messages"][0]["content"] == "Question?" for call in tokenizer.calls)


def test_missing_official_chat_template_fails_closed() -> None:
    tokenizer = CharTokenizer()
    tokenizer.chat_template = None
    with pytest.raises(MODULE.DiagnosticValidationError, match="no official chat template"):
        MODULE.interface_prefix(tokenizer, "Question?", "official_chat_template")


def test_newline_retokenization_is_reported_not_interpreted_as_append_only() -> None:
    class RetokenizingTokenizer(CharTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            values = super().encode(text, add_special_tokens=add_special_tokens)
            if text.endswith("a\n"):
                return values[:-2] + [700]
            return values

    row = _row()
    row["candidate_answers"] = {
        role: "a" for role in MODULE.primary.CANDIDATE_ROLES
    }
    audit = MODULE.preflight_audit([row], RetokenizingTokenizer())
    assert audit["candidate_sequences_where_newline_is_not_append_only"] == {
        "raw_causal": 4,
        "official_chat_template": 4,
    }


def test_generation_mapping_is_deterministic_and_preserves_ambiguity() -> None:
    candidates = _row()["candidate_answers"]
    exact = MODULE.map_generation("  A.\n", candidates)
    assert exact["strict_full_exact"]["role"] == "queried_belief"
    first = MODULE.map_generation("bb\nexplanation", candidates)
    assert first["first_nonempty_line_exact"]["role"] == "reality"
    ambiguous = MODULE.map_generation("a and bb", candidates)
    assert ambiguous["unique_candidate_mention"]["status"] == "ambiguous"
    unmapped = MODULE.map_generation("none", candidates)
    assert unmapped["strict_full_exact"]["status"] == "unmapped"
    colliding = dict(candidates)
    colliding["reality"] = "A"
    with pytest.raises(MODULE.DiagnosticValidationError, match="collide"):
        MODULE.map_generation("a", colliding)


def test_variable_length_candidate_scoring_uses_per_sequence_offsets() -> None:
    torch = pytest.importorskip("torch")

    class OracleModel:
        def __init__(self) -> None:
            self.embedding = SimpleNamespace(weight=torch.zeros(1))

        def get_input_embeddings(self) -> Any:
            return self.embedding

        def __call__(
            self,
            *,
            input_ids: Any,
            attention_mask: Any,
            logits_to_keep: int,
            use_cache: bool,
        ) -> Any:
            assert use_cache is False
            assert attention_mask.shape == input_ids.shape
            batch, width = input_ids.shape
            vocab = 1000
            logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
            for batch_index in range(batch):
                for position in range(width - 1):
                    logits[batch_index, position, input_ids[batch_index, position + 1]] = 9
            return SimpleNamespace(logits=logits[:, -logits_to_keep:, :])

    result = MODULE.score_arm_batch(
        OracleModel(), CharTokenizer(), [_row()], "raw_causal", "no_terminator"
    )[0]
    assert result["candidate_token_counts"] == {
        "queried_belief": 2,
        "reality": 3,
        "other_agent": 4,
        "object_distractor": 5,
    }
    for role, count in result["candidate_token_counts"].items():
        assert len(result["candidate_token_logprobs"][role]) == count
        assert result["candidate_sequence_logprob_sum"][role] < 0


def test_greedy_generation_overrides_sampling_defaults_and_handles_multi_eos() -> None:
    torch = pytest.importorskip("torch")
    tokenizer = CharTokenizer()

    class FakeGenerationModel:
        config = SimpleNamespace(max_position_embeddings=4096)
        generation_config = SimpleNamespace(eos_token_id=[99, 100], do_sample=True)

        def __init__(self) -> None:
            self.embedding = SimpleNamespace(weight=torch.zeros(1))
            self.kwargs: dict[str, Any] = {}

        def get_input_embeddings(self) -> Any:
            return self.embedding

        def generate(self, *, input_ids: Any, attention_mask: Any, **kwargs: Any) -> Any:
            self.kwargs = kwargs
            assert attention_mask.shape == input_ids.shape
            continuation = torch.tensor(
                [[ord("a") + 1, 100, tokenizer.pad_token_id]], dtype=torch.long
            ).repeat(input_ids.shape[0], 1)
            return torch.cat([input_ids, continuation], dim=1)

    model = FakeGenerationModel()
    result = MODULE.generate_batch(
        model, tokenizer, [_row()], "raw_causal", max_new_tokens=3
    )[0]
    assert model.kwargs["do_sample"] is False
    assert model.kwargs["num_beams"] == 1
    assert model.kwargs["num_return_sequences"] == 1
    assert model.kwargs["eos_token_id"] == [99, 100]
    assert result["generated_token_ids"] == [ord("a") + 1]
    assert result["stop_token_id"] == 100
    assert result["mapping"]["strict_full_exact"]["role"] == "queried_belief"


def test_direct_smoke_call_requires_exact_acknowledgement_before_any_model_load(
    tmp_path: Path,
) -> None:
    bundle = MODULE.load_bundle(CONTRACT, ROOT)
    rows, worlds = MODULE.select_rows(bundle, 1)
    identity = MODULE.primary.validate_model_identity(
        bundle.primary_bundle,
        "qwen25_7b_instruct",
        ROOT,
        verify_all_files=False,
    )
    with pytest.raises(MODULE.DiagnosticAuthorizationError):
        MODULE.run_engineering_smoke(
            bundle,
            identity,
            rows,
            worlds,
            tmp_path,
            1,
            0.5,
            4,
            acknowledgement={},
        )
    assert not any(tmp_path.iterdir())


def test_preflight_report_can_never_be_scientific_evidence() -> None:
    bundle = MODULE.load_bundle(CONTRACT, ROOT)
    rows, worlds = MODULE.select_rows(bundle, 1)
    identity = MODULE.primary.validate_model_identity(
        bundle.primary_bundle,
        "qwen25_7b_instruct",
        ROOT,
        verify_all_files=False,
    )
    report = MODULE.preflight_report(
        bundle, identity, rows, worlds, MODULE.primary.load_tokenizer(identity)
    )
    assert report["fixture"] is False
    assert report["claim_eligible"] is False
    assert report["gate_evaluation_performed"] is False
    assert report["scientific_gate_verdict"] is None
    assert report["model_loaded"] is False
    assert report["model_execution_performed"] is False
