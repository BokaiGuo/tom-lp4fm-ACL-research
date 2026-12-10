from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "compare_acl2027_intervention_scopes.py"
SPEC = importlib.util.spec_from_file_location("compare_scopes", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def run(scope: str, hidden: float) -> dict:
    return {
        "intervention_scope": scope,
        "claim_eligible": False,
        "baseline_replay": {"gate_pass": True},
        "model_path": "model",
        "model_config_sha256": "a",
        "model_index_sha256": "b",
        "tokenizer_sha256": "c",
        "scores_path": "scores.csv",
        "scores_sha256": "d",
        "dtype": "bfloat16",
        "seed": 42,
        "layers": [8],
        "top_k_per_layer": 16,
        "selected_neurons_by_layer": {"8": [1, 2]},
        "selection_cell": {"axis": "x"},
        "split": {"world_disjoint": True},
        "selected_intervention": {
            "hidden_margin_delta_mean": hidden,
            "correct_margin_delta_mean": 0.01,
            "correct_winner_preservation": 1.0,
            "hidden_original_error_preservation": 1.0,
            "hidden_rescue_rate": 0.0,
        },
        "selected_hidden_effect_empirical_p_against_random": 0.2,
    }


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_builds_fail_closed_paired_comparison(tmp_path: Path) -> None:
    query_path = tmp_path / "query.json"
    control_path = tmp_path / "control.json"
    query = run("query_only", 0.15)
    control = run("continuation_only", 0.01)
    write(query_path, query)
    write(control_path, control)
    result = MODULE.build_comparison(query, control, query_path, control_path)
    assert result["claim_eligible"] is False
    assert result["hidden_margin"]["query_minus_continuation"] == pytest.approx(0.14)
    assert result["hidden_margin"]["query_to_continuation_ratio"] == pytest.approx(15)
    assert result["verdict"]["query_effect_exceeds_continuation_control"] is True
    assert result["verdict"]["gate_c_pass"] is False


def test_rejects_unpaired_components(tmp_path: Path) -> None:
    query_path = tmp_path / "query.json"
    control_path = tmp_path / "control.json"
    query = run("query_only", 0.15)
    control = run("continuation_only", 0.01)
    control["selected_neurons_by_layer"] = {"8": [999]}
    write(query_path, query)
    write(control_path, control)
    with pytest.raises(ValueError, match="selected_neurons_by_layer"):
        MODULE.build_comparison(query, control, query_path, control_path)


def test_rejects_claim_eligible_smoke(tmp_path: Path) -> None:
    query_path = tmp_path / "query.json"
    control_path = tmp_path / "control.json"
    query = run("query_only", 0.15)
    control = run("continuation_only", 0.01)
    query["claim_eligible"] = True
    write(query_path, query)
    write(control_path, control)
    with pytest.raises(ValueError, match="claim_eligible=false"):
        MODULE.build_comparison(query, control, query_path, control_path)
