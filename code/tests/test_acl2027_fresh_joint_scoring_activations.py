from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_acl2027_fresh_joint_scoring_activations.py"
CONTRACT_PATH = (
    ROOT
    / "acl2027_workspace"
    / "fresh_joint_scoring_activation_contract_20261120.json"
)
SPEC = importlib.util.spec_from_file_location("fresh_joint_runner", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) + 2 for character in text]


class RetokenizingTokenizer(CharacterTokenizer):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        values = super().encode(text, add_special_tokens=add_special_tokens)
        if text.endswith(" candidate\n"):
            values[0] += 1
        return values


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_shipped_bundle_is_complete_and_locally_unauthorized() -> None:
    bundle = MODULE.validate_input_bundle(CONTRACT_PATH, ROOT)

    assert len(bundle.rows) == 2880
    assert len({row["world_id"] for row in bundle.rows}) == 360
    assert bundle.contract["status"] == "local_draft_execution_unauthorized"
    assert bundle.contract["claim_eligible"] is False
    assert bundle.contract["authorization"]["current_scoring_authorized"] is False


def test_model_identity_quick_check_uses_exact_frozen_checkpoint() -> None:
    bundle = MODULE.validate_input_bundle(CONTRACT_PATH, ROOT)
    identity = MODULE.validate_model_identity(
        bundle,
        "llama32_3b_instruct",
        ROOT,
        verify_all_files=False,
    )

    assert identity.precision == "bfloat16"
    assert identity.revision == "e443548a5da3c59ed14484f4bf4a3c61cccd7cab"
    assert identity.local_path.is_dir()
    assert identity.tokenizer_sha256 == (
        "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"
    )


def test_joint_candidate_includes_newline_and_requires_exact_prefix() -> None:
    tokenizer = CharacterTokenizer()
    prompt_ids, suffix = MODULE.joint_terminated_candidate_ids(
        tokenizer, "Prompt:", "candidate"
    )

    assert prompt_ids == tokenizer.encode("Prompt:", add_special_tokens=False)
    assert suffix == tokenizer.encode(" candidate\n", add_special_tokens=False)
    with pytest.raises(MODULE.InputValidationError, match="retokenizes"):
        MODULE.joint_terminated_candidate_ids(
            RetokenizingTokenizer(), "Prompt:", "candidate"
        )


def test_estimands_preserve_exact_hidden_wrong_winner() -> None:
    result = MODULE.compute_estimands(
        {
            "queried_belief": -2.0,
            "reality": -3.0,
            "other_agent": -1.0,
            "object_distractor": -4.0,
        }
    )

    assert result == {
        "P": 1,
        "F": 0,
        "H": 1,
        "W": "other_agent",
        "V": 1.0,
    }


def test_estimands_emit_tie_instead_of_arbitrary_winner() -> None:
    result = MODULE.compute_estimands(
        {
            "queried_belief": -1.0,
            "reality": -2.0,
            "other_agent": -1.0,
            "object_distractor": -4.0,
        }
    )
    assert result["W"] == "TIE"
    assert result["F"] == 0


def test_complete_sequence_scoring_aligns_every_suffix_token() -> None:
    torch = pytest.importorskip("torch")

    class NextTokenOracle:
        def __init__(self) -> None:
            self._embedding = SimpleNamespace(weight=torch.empty(1))

        def get_input_embeddings(self):
            return self._embedding

        def __call__(self, *, input_ids, attention_mask, logits_to_keep, use_cache):
            assert use_cache is False
            batch, length = input_ids.shape
            vocab = 256
            logits = torch.full((batch, logits_to_keep, vocab), -12.0)
            first_position = length - logits_to_keep
            for batch_index in range(batch):
                for local_position in range(logits_to_keep - 1):
                    absolute_position = first_position + local_position
                    target = int(input_ids[batch_index, absolute_position + 1])
                    logits[batch_index, local_position, target] = 12.0
            return SimpleNamespace(logits=logits)

    row = {
        "cell_id": "cell",
        "prompt": "Q:",
        "candidate_answers": {
            "queried_belief": "a",
            "reality": "b",
            "other_agent": "c",
            "object_distractor": "d",
        },
    }
    scores, candidate_ids, token_scores, prompt_counts = MODULE.score_candidate_batch(
        NextTokenOracle(), CharacterTokenizer(), [row]
    )
    assert prompt_counts == [2]
    assert all(len(candidate_ids[0][role]) == 3 for role in MODULE.CANDIDATE_ROLES)
    assert all(
        all(value > -1e-6 for value in token_scores[0][role])
        for role in MODULE.CANDIDATE_ROLES
    )
    assert all(abs(scores[0][role]) < 1e-6 for role in MODULE.CANDIDATE_ROLES)


def test_full_logits_fallback_aligns_mixed_prompt_and_suffix_lengths() -> None:
    torch = pytest.importorskip("torch")

    class FullLogitsOracle:
        def __init__(self) -> None:
            self._embedding = SimpleNamespace(weight=torch.empty(1))

        def get_input_embeddings(self):
            return self._embedding

        def __call__(self, *, input_ids, attention_mask, use_cache):
            assert use_cache is False
            batch, length = input_ids.shape
            vocab = 256
            logits = torch.full((batch, length, vocab), -12.0)
            for batch_index in range(batch):
                for position in range(length - 1):
                    target = int(input_ids[batch_index, position + 1])
                    logits[batch_index, position, target] = 12.0
            return SimpleNamespace(logits=logits)

    rows = [
        {
            "cell_id": "short",
            "prompt": "Q:",
            "candidate_answers": {role: "a" for role in MODULE.CANDIDATE_ROLES},
        },
        {
            "cell_id": "long",
            "prompt": "A much longer question:",
            "candidate_answers": {role: "abc" for role in MODULE.CANDIDATE_ROLES},
        },
    ]
    scores, _, token_scores, prompt_counts = MODULE.score_candidate_batch(
        FullLogitsOracle(), CharacterTokenizer(), rows
    )

    assert prompt_counts == [2, len(rows[1]["prompt"])]
    for row_index, expected_suffix_width in enumerate((len(" a\n"), len(" abc\n"))):
        assert {
            len(token_scores[row_index][role]) for role in MODULE.CANDIDATE_ROLES
        } == {expected_suffix_width}
        assert all(abs(scores[row_index][role]) < 1e-6 for role in MODULE.CANDIDATE_ROLES)


def test_full_logits_fallback_rejects_unexpected_output_width_and_propagates_errors() -> None:
    torch = pytest.importorskip("torch")
    input_ids = torch.ones((1, 5), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    class WrongWidth:
        def __call__(self, *, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=torch.zeros((1, 4, 8)))

    class InternalFailure:
        def __call__(self, *, input_ids, attention_mask, use_cache):
            raise TypeError("failure inside the model forward")

    with pytest.raises(MODULE.InputValidationError, match="unexpected time width"):
        MODULE.forward_logits_tail(WrongWidth(), input_ids, attention_mask, 2)
    with pytest.raises(TypeError, match="failure inside the model forward"):
        MODULE.forward_logits_tail(InternalFailure(), input_ids, attention_mask, 2)


def test_runtime_fingerprint_is_meta_safe_and_records_offload_coverage() -> None:
    torch = pytest.importorskip("torch")

    class Dispatched(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cpu_weight = torch.nn.Parameter(
                torch.tensor([1.0, 2.0]), requires_grad=False
            )
            self.meta_weight = torch.nn.Parameter(
                torch.empty(3, device="meta"), requires_grad=False
            )
            self.hf_device_map = {"cpu_weight": "cpu", "meta_weight": "disk"}

    first = MODULE.parameter_runtime_fingerprint(Dispatched())
    second = MODULE.parameter_runtime_fingerprint(Dispatched())

    assert first == second
    assert first["parameter_count"] == 2
    assert first["meta_parameter_count"] == 1
    assert first["content_sampled_parameter_count"] == 1
    assert first["content_sample_coverage"] == 0.5
    assert first["parameter_device_type_counts"] == {"cpu": 1, "meta": 1}
    assert first["hf_device_map"] == {
        "cpu_weight": "cpu",
        "meta_weight": "disk",
    }


def test_surface_baseline_contains_all_frozen_fields() -> None:
    bundle = MODULE.validate_input_bundle(CONTRACT_PATH, ROOT)
    row = bundle.rows[0]
    tokenizer = CharacterTokenizer()
    candidate_ids = {
        role: MODULE.joint_terminated_candidate_ids(
            tokenizer, row["prompt"], row["candidate_answers"][role]
        )[1]
        for role in MODULE.CANDIDATE_ROLES
    }
    scores = {
        "queried_belief": -1.0,
        "reality": -2.0,
        "other_agent": -3.0,
        "object_distractor": -4.0,
    }
    string_frequency = {
        row["candidate_answers"][role]: 8 for role in MODULE.CANDIDATE_ROLES
    }
    token_frequency = {
        token: 16 for values in candidate_ids.values() for token in values
    }
    baseline = MODULE.surface_baseline(
        row,
        len(tokenizer.encode(row["prompt"], add_special_tokens=False)),
        candidate_ids,
        scores,
        string_frequency,
        token_frequency,
    )
    required = set(bundle.contract["surface_baseline"]["required_fields"])
    assert required.issubset(baseline)
    assert baseline["pairwise_margin"] == 1.0
    assert baseline["full_set_margin"] == 1.0


def test_missing_authorization_refuses_real_execution() -> None:
    bundle = MODULE.validate_input_bundle(CONTRACT_PATH, ROOT)
    identity = MODULE.validate_model_identity(
        bundle, "llama32_3b_instruct", ROOT, verify_all_files=False
    )
    authorized, reasons, payload = MODULE.validate_authorization(
        bundle, identity, None, ["discovery"]
    )

    assert authorized is False
    assert reasons == ["authorization_file_missing"]
    assert payload is None


@pytest.mark.parametrize(
    "splits",
    (["validation"], ["locked_test"], ["discovery", "validation"]),
)
def test_engineering_smoke_can_never_touch_validation_or_locked_test(
    splits: list[str],
) -> None:
    with pytest.raises(MODULE.AuthorizationError, match="restricted to split=discovery"):
        MODULE.validate_engineering_smoke_request(splits, 1, True)


def test_engineering_smoke_requires_ack_and_is_never_claim_eligible() -> None:
    with pytest.raises(MODULE.AuthorizationError, match="acknowledge"):
        MODULE.validate_engineering_smoke_request(["discovery"], 1, False)
    with pytest.raises(MODULE.InputValidationError, match="positive deterministic"):
        MODULE.validate_engineering_smoke_request(["discovery"], None, True)
    MODULE.validate_engineering_smoke_request(["discovery"], 1, True)
    policy = MODULE.execution_policy("engineering_smoke")
    assert policy == {
        "execution_mode": "engineering_smoke",
        "evidence_class": "real_data_exploratory_smoke",
        "fixture": False,
        "claim_eligible": False,
        "scientific_gate_status": "not_evaluated_exploratory_smoke",
        "scientific_gate_verdict": None,
        "scientific_gate_pass": False,
    }
    with pytest.raises(MODULE.AuthorizationError, match="acknowledgement payload"):
        MODULE.validate_engineering_smoke_acknowledgement(
            {"acknowledgement_flag_present": True, "claim_eligible": True}, 1
        )
    MODULE.validate_engineering_smoke_acknowledgement(
        {
            "authorization_mode": "explicit_exploratory_engineering_smoke_only",
            "external_scientific_authorization_used": False,
            "acknowledgement_flag_present": True,
            "evidence_class": "real_data_exploratory_smoke",
            "fixture": False,
            "claim_eligible": False,
            "selected_splits": ["discovery"],
            "world_limit": 1,
        },
        1,
    )


def test_engineering_smoke_world_limit_is_deterministic_and_world_complete() -> None:
    rows = [
        {"world_id": world, "split": split, "fractional_run": run}
        for world, split in (("w2", "discovery"), ("w1", "discovery"), ("v1", "validation"))
        for run in range(1, 9)
    ]
    selected, worlds = MODULE.select_execution_rows(rows, ["discovery"], 1)
    assert worlds == ["w1"]
    assert len(selected) == 8
    assert {row["fractional_run"] for row in selected} == set(range(1, 9))


def test_current_local_contract_rejects_even_plausible_authorization(
    tmp_path: Path,
) -> None:
    bundle = MODULE.validate_input_bundle(CONTRACT_PATH, ROOT)
    identity = MODULE.validate_model_identity(
        bundle, "llama32_3b_instruct", ROOT, verify_all_files=False
    )
    authorization = tmp_path / "authorization.json"
    authorization.write_text(
        json.dumps(
            {
                "schema_version": MODULE.AUTHORIZATION_SCHEMA,
                "status": "externally_timestamped_execution_authorized",
                "fixture": False,
                "claim_eligible": True,
                "scoring_authorized": True,
                "activation_extraction_authorized": True,
                "execution_contract_sha256": bundle.hashes["execution_contract"],
                "design_contract_sha256": bundle.hashes["design_contract"],
                "model_panel_sha256": bundle.hashes["model_panel"],
                "corpus_sha256": bundle.hashes["corpus"],
                "split_manifest_sha256": bundle.hashes["split_manifest"],
                "model_analysis_id": identity.analysis_id,
                "authorized_splits": ["discovery"],
                "external_timestamp": {
                    "uri": "https://invalid.example/frozen",
                    "timestamp_utc": "2026-11-20T00:00:00Z",
                    "artifact_sha256": "a" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    authorized, reasons, _ = MODULE.validate_authorization(
        bundle, identity, authorization, ["discovery"]
    )
    assert authorized is False
    assert "execution_contract_status_not_authorized" in reasons
    assert "execution_contract_claim_eligible_not_true" in reasons


def test_locked_test_requires_unlock_and_selection_freeze(tmp_path: Path) -> None:
    bundle = MODULE.validate_input_bundle(CONTRACT_PATH, ROOT)
    identity = MODULE.validate_model_identity(
        bundle, "llama32_3b_instruct", ROOT, verify_all_files=False
    )
    authorization = tmp_path / "authorization.json"
    authorization.write_text(
        json.dumps(
            {
                "schema_version": MODULE.AUTHORIZATION_SCHEMA,
                "status": "externally_timestamped_execution_authorized",
                "fixture": False,
                "claim_eligible": True,
                "scoring_authorized": True,
                "activation_extraction_authorized": True,
                "execution_contract_sha256": bundle.hashes["execution_contract"],
                "design_contract_sha256": bundle.hashes["design_contract"],
                "model_panel_sha256": bundle.hashes["model_panel"],
                "corpus_sha256": bundle.hashes["corpus"],
                "split_manifest_sha256": bundle.hashes["split_manifest"],
                "model_analysis_id": identity.analysis_id,
                "authorized_splits": ["locked_test"],
                "external_timestamp": {
                    "uri": "https://invalid.example/frozen",
                    "timestamp_utc": "2026-11-20T00:00:00Z",
                    "artifact_sha256": "b" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    _, reasons, _ = MODULE.validate_authorization(
        bundle, identity, authorization, ["locked_test"]
    )
    assert "locked_test_unlock_not_authorized" in reasons
    assert "locked_test_selection_freeze_missing" in reasons


def test_adaptive_oom_retries_only_uncommitted_work() -> None:
    attempts = []
    cleared = []

    def process(rows: list[dict], size: int) -> str:
        attempts.append(size)
        if size > 1:
            raise RuntimeError("CUDA out of memory")
        return "complete"

    result, used, audit = MODULE.adaptive_microbatch(
        [{"cell_id": "a"}],
        4,
        process,
        lambda: cleared.append(True),
        allow_adaptive=True,
    )
    assert result == "complete"
    assert used == 1
    assert attempts == [4, 2, 1]
    assert len(cleared) == 2
    assert audit[-1]["status"] == "success"


def test_adaptive_oom_at_one_fails_without_cpu_fallback() -> None:
    def process(rows: list[dict], size: int) -> None:
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(MODULE.FatalOOMError, match="CPU fallback is prohibited"):
        MODULE.adaptive_microbatch(
            [{"cell_id": "a"}],
            1,
            process,
            lambda: None,
            allow_adaptive=False,
        )


def test_authorized_scientific_execution_rejects_noncanonical_microbatch() -> None:
    canonical = MODULE.numerical_execution_policy("authorized", 1)
    assert canonical == {
        "numerical_policy_id": MODULE.AUTHORIZED_NUMERICAL_POLICY_ID,
        "microbatch_size": 1,
        "adaptive_oom_allowed": False,
        "batch_shape_claim_eligible": True,
    }
    for size in (2, 4, 8):
        with pytest.raises(
            MODULE.InputValidationError,
            match="requires canonical microbatch_size=1",
        ):
            MODULE.numerical_execution_policy("authorized", size)


def test_engineering_smoke_allows_variable_diagnostic_microbatch_sizes() -> None:
    for size in (1, 2, 4, 8):
        policy = MODULE.numerical_execution_policy("engineering_smoke", size)
        assert policy["microbatch_size"] == size
        assert policy["numerical_policy_id"] == MODULE.SMOKE_NUMERICAL_POLICY_ID
        assert policy["adaptive_oom_allowed"] is True
        assert policy["batch_shape_claim_eligible"] is False


def test_unlicensed_adaptive_oom_does_not_change_batch_shape() -> None:
    attempted: list[int] = []
    cleared: list[bool] = []

    def process(rows: list[dict], size: int) -> None:
        attempted.append(size)
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(MODULE.FatalOOMError, match="Adaptive microbatch changes are prohibited"):
        MODULE.adaptive_microbatch(
            [{"cell_id": "a"}],
            4,
            process,
            lambda: cleared.append(True),
            allow_adaptive=False,
        )
    assert attempted == [4]
    assert cleared == [True]


def test_numerical_run_signature_separates_batch_shapes_on_resume(
    tmp_path: Path,
) -> None:
    rows = [{"cell_id": "cell-a", "split": "discovery"}]
    behavioral = [{"cell_id": "cell-a", "split": "discovery"}]
    arrays = {
        "stimulus_id": np.asarray(["cell-a"]),
        "residual_stream__layer_000": np.zeros((1, 3), dtype=np.float16),
    }
    base = {"model": "llama32_3b_instruct", "split": "discovery"}
    signature_one = MODULE.canonical_sha256(
        {
            **base,
            **MODULE.numerical_run_signature_fields("engineering_smoke", 1),
        }
    )
    signature_two = MODULE.canonical_sha256(
        {
            **base,
            **MODULE.numerical_run_signature_fields("engineering_smoke", 2),
        }
    )
    assert signature_one != signature_two
    MODULE.commit_chunk(
        tmp_path,
        "discovery",
        0,
        rows,
        behavioral,
        arrays,
        signature_one,
        1,
        [{"microbatch_size": 1, "status": "success"}],
    )
    with pytest.raises(MODULE.InputValidationError, match="run signature mismatch"):
        MODULE.validate_resume_chunks(tmp_path, rows, 1, signature_two)


def test_resume_accepts_only_hash_verified_committed_chunks(tmp_path: Path) -> None:
    rows = [
        {"cell_id": "cell-a", "split": "discovery"},
        {"cell_id": "cell-b", "split": "discovery"},
    ]
    behavioral = [
        {"cell_id": "cell-a", "split": "discovery"},
        {"cell_id": "cell-b", "split": "discovery"},
    ]
    arrays = {
        "stimulus_id": np.asarray(["cell-a", "cell-b"]),
        "residual_stream__layer_000": np.zeros((2, 3), dtype=np.float16),
    }
    signature = "c" * 64
    MODULE.commit_chunk(
        tmp_path,
        "discovery",
        0,
        rows,
        behavioral,
        arrays,
        signature,
        1,
        [{"microbatch_size": 1, "status": "success"}],
    )
    completed = MODULE.validate_resume_chunks(tmp_path, rows, 2, signature)
    assert completed == {"discovery__00000_00002"}

    behavior = next((tmp_path / "chunks" / "discovery").glob("*.behavior.jsonl"))
    behavior.write_text("corrupt\n", encoding="utf-8")
    with pytest.raises(MODULE.InputValidationError, match="corruption"):
        MODULE.validate_resume_chunks(tmp_path, rows, 2, signature)


def test_parameter_update_count_detects_version_changes() -> None:
    before = {"versions": {"a": 0, "b": 0}}
    after = {"versions": {"a": 0, "b": 1}}
    assert MODULE.parameter_update_count(before, after) == 1


def test_inference_tensor_without_version_counter_is_audited_not_crashed() -> None:
    torch = pytest.importorskip("torch")
    with torch.inference_mode():
        inference_parameter = torch.nn.Parameter(
            torch.tensor([1.0, 2.0]), requires_grad=False
        )

    assert MODULE.parameter_version_value(inference_parameter) is None

    class InferenceModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = inference_parameter

    snapshot = MODULE.parameter_version_snapshot(InferenceModule())
    fingerprint = MODULE.parameter_runtime_fingerprint(InferenceModule())
    assert snapshot["versions"] == {"weight": None}
    assert snapshot["version_tracked_parameter_count"] == 0
    assert snapshot["version_untracked_parameter_count"] == 1
    assert fingerprint["version_tracked_parameter_count"] == 0
    assert fingerprint["version_untracked_parameter_count"] == 1
    assert MODULE.parameter_update_count(snapshot, snapshot) == 0


def test_loaded_model_runtime_audit_requires_unquantized_bfloat16() -> None:
    torch = pytest.importorskip("torch")
    good = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
    for parameter in good.parameters():
        parameter.requires_grad_(False)
    audit = MODULE.validate_loaded_model(good)
    assert audit["floating_parameter_dtype_counts"] == {"torch.bfloat16": 1}

    bad = torch.nn.Linear(3, 2, bias=False, dtype=torch.float32)
    for parameter in bad.parameters():
        parameter.requires_grad_(False)
    with pytest.raises(RuntimeError, match="not uniformly bfloat16"):
        MODULE.validate_loaded_model(bad)


def test_contract_rejects_any_training_permission() -> None:
    contract = MODULE.load_json(CONTRACT_PATH)
    changed = copy.deepcopy(contract)
    changed["scope"]["fine_tuning_allowed"] = True
    with pytest.raises(MODULE.InputValidationError, match="fine_tuning_allowed"):
        MODULE.validate_contract(changed)


def test_contract_freezes_canonical_microbatch_and_numerical_policy() -> None:
    contract = MODULE.load_json(CONTRACT_PATH)
    execution = contract["execution"]
    assert execution["microbatch_size_default"] == 1
    assert execution["authorized_scientific_microbatch_size"] == 1
    assert execution["authorized_adaptive_oom_allowed"] is False
    assert execution["authorized_numerical_policy_id"] == (
        MODULE.AUTHORIZED_NUMERICAL_POLICY_ID
    )
    assert execution["run_signature_includes_microbatch_size"] is True
    assert execution["run_signature_includes_numerical_policy_id"] is True

    changed = copy.deepcopy(contract)
    changed["execution"]["microbatch_size_default"] = 2
    with pytest.raises(
        MODULE.InputValidationError,
        match="Execution numerical-policy field changed: microbatch_size_default",
    ):
        MODULE.validate_contract(changed)


def test_contract_freezes_meta_safe_offload_identity_policy() -> None:
    contract = MODULE.load_json(CONTRACT_PATH)
    immutability = contract["immutability"]
    assert (
        immutability[
            "accelerate_meta_placeholders_allowed_for_read_only_cpu_or_disk_offload"
        ]
        is True
    )
    changed = copy.deepcopy(contract)
    changed["immutability"][
        "accelerate_meta_placeholders_allowed_for_read_only_cpu_or_disk_offload"
    ] = False
    with pytest.raises(MODULE.InputValidationError, match="Immutability field changed"):
        MODULE.validate_contract(changed)
