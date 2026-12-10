from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import DynamicCache


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/probe_acl2027_phi35_dynamic_cache_compatibility.py"
CONTRACT = ROOT / "acl2027_workspace/phi35_dynamic_cache_compatibility_probe_contract_20261120.json"

SPEC = importlib.util.spec_from_file_location("phi35_cache_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _config(**overrides):
    values = {
        "model_type": "phi3",
        "architectures": ["Phi3ForCausalLM"],
        "num_hidden_layers": 2,
        "sliding_window": None,
        "attention_chunk_size": None,
        "layer_types": None,
    }
    values.update(overrides)
    config = SimpleNamespace(**values)
    config.get_text_config = lambda decoder=True: config
    return config


def _adapter(config=None):
    return MODULE.Phi35FrozenDynamicCacheAdapter(
        config=config or _config(),
        analysis_id=MODULE.ANALYSIS_ID,
        revision=MODULE.REVISION,
        modeling_sha256=MODULE.MODELING_SHA256,
    )


def test_contract_is_strictly_nonclaim_and_snapshot_scoped() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    MODULE.validate_contract(contract)
    assert contract["claim_eligible"] is False
    assert contract["scientific_gate_verdict"] is None
    assert contract["scoring_authorized"] is False
    assert contract["training_authorized"] is False
    assert contract["primary_v1_diagnostic_contract_modified"] is False
    assert contract["model_scope"]["snapshot_or_weight_mutation_allowed"] is False
    assert contract["adapter"]["global_monkeypatch_allowed"] is False
    assert contract["adapter"]["other_model_use_allowed"] is False


def test_contract_rejects_claim_or_global_patch_drift() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    contract["claim_eligible"] = True
    with pytest.raises(MODULE.CompatibilityProbeError, match="claim_eligible"):
        MODULE.validate_contract(contract)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    contract["adapter"]["global_monkeypatch_allowed"] = True
    with pytest.raises(MODULE.CompatibilityProbeError, match="global_monkeypatch"):
        MODULE.validate_contract(contract)


def test_adapter_scope_fails_closed_for_other_identity_or_architecture() -> None:
    with pytest.raises(MODULE.CompatibilityProbeError, match="scope"):
        MODULE.Phi35FrozenDynamicCacheAdapter(
            config=_config(),
            analysis_id="other_model",
            revision=MODULE.REVISION,
            modeling_sha256=MODULE.MODELING_SHA256,
        )
    with pytest.raises(MODULE.CompatibilityProbeError, match="model_type"):
        _adapter(_config(model_type="llama"))
    with pytest.raises(MODULE.CompatibilityProbeError, match="architecture"):
        _adapter(_config(architectures=["OtherForCausalLM"]))


def test_adapter_does_not_patch_dynamic_cache_globally() -> None:
    before = {name: hasattr(DynamicCache, name) for name in MODULE.LEGACY_API_NAMES}
    cache = _adapter()
    after = {name: hasattr(DynamicCache, name) for name in MODULE.LEGACY_API_NAMES}
    assert before == after == {name: False for name in MODULE.LEGACY_API_NAMES}
    assert isinstance(cache, DynamicCache)
    assert type(cache) is MODULE.Phi35FrozenDynamicCacheAdapter


def test_seen_tokens_delegates_to_current_sequence_length() -> None:
    cache = _adapter()
    cache.get_seq_length = lambda layer_idx=0: 17 + layer_idx
    assert cache.seen_tokens == 17


@pytest.mark.parametrize(
    ("current_max", "legacy_max"),
    [(-1, None), (-7, None), (None, None), (128, 128)],
)
def test_get_max_length_maps_current_unbounded_sentinel(current_max, legacy_max) -> None:
    cache = _adapter()
    cache.get_max_cache_shape = lambda layer_idx=0: current_max
    assert cache.get_max_length() == legacy_max


@pytest.mark.parametrize(
    ("previous", "maximum", "new", "expected"),
    [
        (0, None, 12, 0),
        (7, None, 3, 7),
        (7, 20, 3, 7),
        (18, 20, 4, 16),
        (25, 20, 4, 16),
    ],
)
def test_get_usable_length_matches_legacy_cache_rule(previous, maximum, new, expected) -> None:
    cache = _adapter()
    cache.get_seq_length = lambda layer_idx=0: previous
    cache.get_max_length = lambda: maximum
    assert cache.get_usable_length(new, layer_idx=1) == expected


def test_get_usable_length_rejects_negative_inputs() -> None:
    cache = _adapter()
    with pytest.raises(MODULE.CompatibilityProbeError, match="nonnegative"):
        cache.get_usable_length(-1)
    with pytest.raises(MODULE.CompatibilityProbeError, match="nonnegative"):
        cache.get_usable_length(1, layer_idx=-1)


def test_native_failure_classifier_accepts_only_exact_known_attribute_error() -> None:
    classified = MODULE.classify_expected_native_cache_failure(
        AttributeError("'DynamicCache' object has no attribute 'get_usable_length'")
    )
    assert classified["missing_attribute"] == "get_usable_length"
    assert classified["status"] == "expected_native_dynamic_cache_api_failure"
    with pytest.raises(AttributeError, match="unrelated"):
        MODULE.classify_expected_native_cache_failure(AttributeError("unrelated"))
    with pytest.raises(RuntimeError, match="boom"):
        MODULE.classify_expected_native_cache_failure(RuntimeError("boom"))


def test_equivalence_requires_all_token_text_and_stop_fields() -> None:
    baseline = {
        "full_sequence_token_ids": [1, 2, 3],
        "new_token_ids": [3],
        "decoded_full_text": "abc",
        "decoded_new_text": "c",
        "stop_reason": "max_new_tokens",
    }
    equal = MODULE.adapter_equivalence(baseline, dict(baseline))
    assert equal["equivalent"] is True
    changed = dict(baseline)
    changed["new_token_ids"] = [4]
    unequal = MODULE.adapter_equivalence(baseline, changed)
    assert unequal["equivalent"] is False
    assert unequal["mismatched_fields"] == ["new_token_ids"]


def test_frozen_custom_code_static_audit_finds_all_three_legacy_apis() -> None:
    sites = MODULE._legacy_api_call_sites(
        ROOT / "runs/coling2027_frozen_model_panel_20261008/phi35_model/modeling_phi3.py"
    )
    assert sites == {
        "seen_tokens": [1291, 1298],
        "get_max_length": [1299],
        "get_usable_length": [333, 451, 741, 1063],
    }


def test_load_inputs_is_discovery_only_and_does_not_hash_weight_shards_in_preflight() -> None:
    inputs = MODULE.load_probe_inputs(
        CONTRACT, ROOT, verify_all_model_files=False
    )
    assert inputs.row["split"] == "discovery"
    assert inputs.row["world_id"] == "ACL27-D-001"
    assert inputs.row["cell_id"] == "ACL27-D-001__FF01"
    assert inputs.row["claim_eligible"] is False
    assert inputs.row["scoring_authorized"] is False
    assert inputs.identity.analysis_id == MODULE.ANALYSIS_ID


def test_preflight_does_not_load_or_run_model(tmp_path: Path, monkeypatch) -> None:
    inputs = MODULE.load_probe_inputs(CONTRACT, ROOT, verify_all_model_files=False)
    monkeypatch.setattr(
        MODULE,
        "load_model",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("model loaded")),
    )
    report = MODULE.run_preflight(inputs, tmp_path / "preflight")
    assert report["status"] == "preflight_complete_no_model_load_or_inference"
    assert report["model_loaded"] is False
    assert report["model_inference_performed"] is False
    assert report["claim_eligible"] is False
    assert report["scientific_gate_verdict"] is None
    assert (tmp_path / "preflight/preflight.json").is_file()


def test_output_directory_must_be_empty(tmp_path: Path) -> None:
    output = tmp_path / "occupied"
    output.mkdir()
    (output / "existing.txt").write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(MODULE.CompatibilityProbeError, match="new or empty"):
        MODULE.prepare_output_dir(output)
