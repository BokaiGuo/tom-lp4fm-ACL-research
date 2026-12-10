from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_acl2027_paired_patching_smoke.py"
SPEC = importlib.util.spec_from_file_location("paired_analysis", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_exact_sign_flip_uses_worlds_as_units() -> None:
    values = np.asarray([0.5, 0.5, 0.0])
    result = MODULE.exact_sign_flip_p(values)
    assert result["greater"] == pytest.approx(0.25)
    assert result["two_sided"] == pytest.approx(0.5)


def test_bootstrap_is_seeded() -> None:
    values = np.asarray([-0.5, 0.0, 0.5, 1.0])
    first = MODULE.bootstrap_mean_ci(values, seed=7, resamples=1000)
    second = MODULE.bootstrap_mean_ci(values, seed=7, resamples=1000)
    assert first == second


def test_validate_rejects_failed_identity_gate() -> None:
    final_info = {
        "claim_eligible": False,
        "evidence_class": "real_data_exploratory_paired_patching",
        "baseline_replay": {"gate_pass": True},
        "heldout_self_patch_identity": {"gate_pass": False},
        "selected_layer": 12,
    }
    with pytest.raises(ValueError, match="Self-patch identity"):
        MODULE.validate_inputs(final_info, [], [], [])


def test_validate_requires_two_directions_per_world() -> None:
    final_info = {
        "claim_eligible": False,
        "evidence_class": "real_data_exploratory_paired_patching",
        "baseline_replay": {"gate_pass": True},
        "heldout_self_patch_identity": {"gate_pass": True},
        "selected_layer": 12,
    }
    matched = [
        {
            "world": "w1",
            "direction": "correct_to_hidden",
            "split": "test",
            "layer": "12",
        }
    ]
    control = [
        {
            "world": "w1",
            "direction": "correct_to_hidden",
            "donor_world": "w2",
        }
    ]
    identity = [
        {"winner_identity": "1", "within_tolerance": "1"},
        {"winner_identity": "1", "within_tolerance": "1"},
    ]
    with pytest.raises(ValueError, match="both intervention directions"):
        MODULE.validate_inputs(final_info, matched, control, identity)
