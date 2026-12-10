from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_acl2027_discovery_interface_diagnostics.py"
OUTPUT = (
    ROOT
    / "results"
    / "acl2027"
    / "discovery_interface_diagnostic_analysis_20261120"
    / "analysis.json"
)
RUN_2W = ROOT / "results" / "acl2027" / "interface_smoke_llama_2w_20261120"
RUN_12W = ROOT / "results" / "acl2027" / "interface_smoke_llama_12w_20261120"
SPEC = importlib.util.spec_from_file_location("acl2027_interface_analysis", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _first_row() -> dict:
    return json.loads(
        (RUN_2W / "interface_diagnostic.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )


def test_compute_estimands_matches_pairwise_full_hidden_winner_and_vulnerability() -> None:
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
    tied = MODULE.compute_estimands(
        {
            "queried_belief": -1.0,
            "reality": -2.0,
            "other_agent": -1.0,
            "object_distractor": -3.0,
        }
    )
    assert tied["W"] == "TIE"
    assert tied["F"] == 0


@pytest.mark.parametrize(("run_dir", "rows", "worlds"), [(RUN_2W, 16, 2), (RUN_12W, 96, 12)])
def test_current_exploratory_runs_validate_fail_closed(
    run_dir: Path, rows: int, worlds: int
) -> None:
    manifest, records, artifact = MODULE.validate_run(run_dir / "manifest.json")
    assert manifest["claim_eligible"] is False
    assert manifest["scientific_gate_verdict"] is None
    assert manifest["target_model_training_performed"] is False
    assert manifest["pre_run_weight_fingerprint"] == manifest["post_run_weight_fingerprint"]
    assert len(records) == rows
    assert len({row["world_id"] for row in records}) == worlds
    assert MODULE.sha256(artifact) == manifest["artifact"]["sha256"]


def test_arm_validation_rejects_score_piece_inconsistency() -> None:
    row = _first_row()
    arm_name = "raw_causal__no_terminator"
    arm = copy.deepcopy(row["scoring_arms"][arm_name])
    arm["candidate_sequence_logprob_sum"]["queried_belief"] += 1.0
    with pytest.raises(MODULE.AnalysisValidationError, match="sum score disagrees"):
        MODULE._validate_arm(arm_name, arm, "fixture-cell")


def test_world_cluster_bootstrap_is_deterministic_and_uses_worlds() -> None:
    values = {"world-a": 0.0, "world-b": 1.0, "world-c": 0.5}
    first = MODULE.world_cluster_bootstrap(values, seed=7, draws=1000)
    second = MODULE.world_cluster_bootstrap(values, seed=7, draws=1000)
    assert first == second
    assert first["estimate"] == pytest.approx(0.5)
    assert first["clusters"] == 3
    assert first["cluster_unit"] == "world_id"
    assert first["ci95_low"] <= first["estimate"] <= first["ci95_high"]


def test_current_12w_analysis_exposes_length_confound_and_sum_mean_flips() -> None:
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    run = payload["runs"]["interface_smoke_llama_12w_20261120"]
    lengths = run["candidate_token_length"]
    assert lengths["raw_causal__no_terminator"][
        "rows_with_unequal_candidate_token_lengths"
    ] == 0
    assert lengths["raw_causal__newline_terminator"][
        "rows_with_unequal_candidate_token_lengths"
    ] == 0
    assert lengths["official_chat_template__no_terminator"][
        "rows_with_unequal_candidate_token_lengths"
    ] == 48
    assert lengths["official_chat_template__newline_terminator"][
        "rows_with_unequal_candidate_token_lengths"
    ] == 48

    flips = run["sum_vs_mean_winner_flips"]
    assert flips["raw_causal__no_terminator"]["winner_flip_count"] == 0
    assert flips["raw_causal__newline_terminator"]["winner_flip_count"] == 0
    assert flips["official_chat_template__no_terminator"]["winner_flip_count"] == 5
    assert flips["official_chat_template__newline_terminator"]["winner_flip_count"] == 14
    for arm in MODULE.ARMS:
        assert flips[arm]["by_candidate_length_balance"][
            "equal_candidate_lengths"
        ]["winner_flips"] == 0


def test_every_score_basis_arm_and_paired_contrast_is_reported() -> None:
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    for run in payload["runs"].values():
        assert set(run["scoring_estimands"]) == set(MODULE.SCORE_BASES)
        assert set(run["paired_interface_contrasts"]) == set(MODULE.SCORE_BASES)
        for basis in MODULE.SCORE_BASES:
            assert set(run["scoring_estimands"][basis]) == set(MODULE.ARMS)
            assert set(run["paired_interface_contrasts"][basis]) == set(
                MODULE.CONTRASTS
            )
            for arm_summary in run["scoring_estimands"][basis].values():
                assert set(arm_summary) >= {"P", "F", "H", "W", "V"}
            for contrast in run["paired_interface_contrasts"][basis].values():
                assert contrast["paired_worlds"] == run["sample"]["worlds"]
                assert len(contrast["world_effects"]) == run["sample"]["worlds"]
                for metric in ("P", "F", "H", "V", "winner_changed"):
                    interval = contrast["world_cluster_bootstrap_95ci"][metric]
                    assert interval["clusters"] == run["sample"]["worlds"]
                    assert interval["draws"] == MODULE.BOOTSTRAP_DRAWS


def test_generation_mapping_coverage_and_category_distributions_close() -> None:
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    for run in payload["runs"].values():
        for interface in MODULE.INTERFACES:
            generation = run["generation_mapping"][interface]
            assert generation["rows"] == run["sample"]["rows"]
            for policy in MODULE.MAPPING_POLICIES:
                summary = generation["mapping_policies"][policy]
                assert sum(summary["status_counts"].values()) == summary["rows"]
                assert sum(summary["outcome_category_counts"].values()) == summary["rows"]
                assert summary["coverage"] == pytest.approx(
                    summary["mapped"] / summary["rows"]
                )
                if summary["mapped"]:
                    assert sum(
                        summary["mapped_role_distribution_conditional_on_mapped"].values()
                    ) == pytest.approx(1.0)


def test_output_is_explicitly_read_only_exploratory_and_source_bound() -> None:
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert payload["claim_eligible"] is False
    assert payload["scientific_gate_verdict"] is None
    assert payload["gate_evaluation_performed"] is False
    assert payload["read_only_source_analysis"] is True
    assert payload["model_loading_performed"] is False
    assert payload["model_inference_performed"] is False
    assert payload["tokenizer_loading_performed"] is False
    assert payload["training_performed"] is False
    assert payload["parameter_updates_performed"] is False
    assert payload["statistical_contract"]["runs_pooled"] is False
    indexed_runs = {
        run_name
        for run_names in payload["model_run_index"].values()
        for run_name in run_names
    }
    assert set(payload["runs"]) == indexed_runs
    assert {
        "interface_smoke_llama_2w_20261120",
        "interface_smoke_llama_12w_20261120",
    }.issubset(indexed_runs)
    for run in payload["runs"].values():
        for path_key, sha_key in (
            ("manifest_path", "manifest_sha256"),
            ("artifact_path", "artifact_sha256"),
        ):
            path = ROOT / run["source"][path_key]
            assert path.is_file()
            assert MODULE.sha256(path) == run["source"][sha_key]


def test_default_discovery_and_explicit_jsonl_resolution_are_future_run_compatible() -> None:
    defaults = MODULE.resolve_manifests(ROOT, [])
    assert RUN_2W / "manifest.json" in defaults
    assert RUN_12W / "manifest.json" in defaults
    explicit = MODULE.resolve_manifests(
        ROOT, [RUN_2W / "interface_diagnostic.jsonl"]
    )
    assert explicit == [(RUN_2W / "manifest.json").resolve()]

