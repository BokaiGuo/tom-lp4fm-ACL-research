from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "simulate_acl2027_gate_c_power.py"
SPEC = importlib.util.spec_from_file_location("gate_c_power", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_design_alternative_is_distinct_from_minimum() -> None:
    plan = MODULE.build_plan(2000, 7, [180, 240], 0.70)
    assumptions = plan["planning_assumptions"]
    assert assumptions["exact_transfer_minimally_important_effect"] == 0.05
    assert assumptions["exact_transfer_design_alternative_mean"] == pytest.approx(0.15)
    assert plan["scoring_authorized"] is False
    assert plan["target_model_parameter_updates"]["pretraining"] is False


def test_simulation_is_seeded() -> None:
    first = MODULE.simulate([80, 100], 1000, 9, 0.5, 0.05, 0.05)
    second = MODULE.simulate([80, 100], 1000, 9, 0.5, 0.05, 0.05)
    assert first == second


def test_distribution_validation_fails_closed() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        MODULE.validate_distribution(np.asarray([0.0, 1.0]), np.asarray([0.2, 0.2]))
