from __future__ import annotations

import unittest
from argparse import Namespace

from scripts.evaluate_stage3_mechanism import (
    _evidence_scope,
    _filter_rows,
    _gate_rows,
    _patch_gate_values,
    _probe_gate_values,
    _verdict,
)


def _args() -> Namespace:
    return Namespace(
        min_probe_selectivity=0.10,
        min_probe_test_accuracy=0.60,
        min_hard_l3_l1_margin_lift=0.20,
        max_mis_probe_shift=0.75,
        min_story_vs_random_delta=0.20,
        min_story_vs_description_delta=0.05,
        max_random_recovery=0.30,
    )


class Stage3MechanismEvaluatorTests(unittest.TestCase):
    def test_mock_scope_is_scaffold(self) -> None:
        metrics = {
            "mode": "mock",
            "n_train": 192,
            "n_test": 192,
            "n_hard": 360,
        }
        scope = _evidence_scope(
            "auto",
            probe_metrics=metrics,
            patch_mode="hidden_state",
            patch_summary=[{"n": "80"}],
        )
        self.assertEqual(scope, "scaffold")

    def test_small_hidden_state_scope_is_smoke(self) -> None:
        metrics = {
            "mode": "hidden_state",
            "n_train": 16,
            "n_test": 16,
            "n_hard": 20,
        }
        scope = _evidence_scope(
            "auto",
            probe_metrics=metrics,
            patch_mode="hidden_state",
            patch_summary=[{"n": "80"}],
        )
        self.assertEqual(scope, "smoke")

    def test_real_all_gates_pass_promotes_candidate(self) -> None:
        values = {
            "probe_selectivity": 0.30,
            "probe_test_accuracy": 0.80,
            "hard_l3_minus_l1_margin": 0.45,
            "hard_mis_abs_shift_from_l3": 0.20,
            "story_minus_random_delta": 0.80,
            "story_minus_description_delta": 0.30,
            "random_surface_recovery": 0.10,
            "description_minus_story_delta": -0.30,
        }
        gates = _gate_rows(values, _args())
        verdict, reasons, allowed = _verdict("real", gates, values)
        self.assertEqual(verdict, "mechanism_supported_candidate")
        self.assertFalse(reasons)
        self.assertTrue(any("Story-relative patching" in claim for claim in allowed))

    def test_description_dominance_becomes_policy_steering_only(self) -> None:
        values = {
            "probe_selectivity": 0.30,
            "probe_test_accuracy": 0.80,
            "hard_l3_minus_l1_margin": 0.45,
            "hard_mis_abs_shift_from_l3": 0.20,
            "story_minus_random_delta": 0.80,
            "story_minus_description_delta": -0.40,
            "random_surface_recovery": 0.10,
            "description_minus_story_delta": 0.40,
        }
        gates = _gate_rows(values, _args())
        verdict, reasons, _allowed = _verdict("real", gates, values)
        self.assertEqual(verdict, "policy_steering_only")
        self.assertIn("Description surfaces dominate story/binding surfaces.", reasons)

    def test_probe_and_patch_values_are_computed_by_surface_family(self) -> None:
        probe_metrics = {
            "test_accuracy_minus_shuffled": 0.25,
            "probe": {"test_accuracy": 0.75},
        }
        hard_summary = [
            {
                "probe": "role_coded_probe",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "info_level": "L1",
                "mean_source_minus_target_margin": "0.2",
            },
            {
                "probe": "role_coded_probe",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "info_level": "L3",
                "mean_source_minus_target_margin": "0.7",
            },
            {
                "probe": "role_coded_probe",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "info_level": "L3-mis-reality",
                "mean_source_minus_target_margin": "0.6",
            },
        ]
        patch_summary = [
            {
                "surface": "source",
                "mean_patch_delta_vs_corrupt": "1.0",
                "mean_recovery_fraction": "0.5",
            },
            {
                "surface": "description_last",
                "mean_patch_delta_vs_corrupt": "0.4",
                "mean_recovery_fraction": "0.2",
            },
            {
                "surface": "random_token",
                "mean_patch_delta_vs_corrupt": "0.1",
                "mean_recovery_fraction": "0.05",
            },
        ]
        values = {
            **_probe_gate_values(probe_metrics, hard_summary),
            **_patch_gate_values(patch_summary),
        }
        self.assertAlmostEqual(values["hard_l3_minus_l1_margin"], 0.5)
        self.assertAlmostEqual(values["hard_mis_abs_shift_from_l3"], 0.1)
        self.assertAlmostEqual(values["story_minus_random_delta"], 0.9)
        self.assertAlmostEqual(values["story_minus_description_delta"], 0.6)

    def test_cell_specific_filter_excludes_unpromoted_misdirection(self) -> None:
        rows = [
            {
                "probe": "role_coded_probe",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "info_level": "L1",
                "mean_source_minus_target_margin": "0.0",
            },
            {
                "probe": "role_coded_probe",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "info_level": "L3",
                "mean_source_minus_target_margin": "1.0",
            },
            {
                "probe": "role_coded_probe",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "info_level": "L3-mis-reality",
                "mean_source_minus_target_margin": "0.9",
            },
            {
                "probe": "role_coded_probe",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "info_level": "L3-mis-other-agent",
                "mean_source_minus_target_margin": "-100.0",
            },
        ]
        filtered = _filter_rows(
            rows,
            pressure_types={"object_decoy"},
            lengths={"1024"},
            info_levels={"L1", "L3", "L3-mis-reality"},
        )
        values = _probe_gate_values(
            {
                "test_accuracy_minus_shuffled": 0.25,
                "probe": {"test_accuracy": 0.8},
            },
            filtered,
        )
        self.assertAlmostEqual(values["hard_l3_minus_l1_margin"], 1.0)
        self.assertAlmostEqual(values["hard_mis_abs_shift_from_l3"], 0.1)


if __name__ == "__main__":
    unittest.main()
