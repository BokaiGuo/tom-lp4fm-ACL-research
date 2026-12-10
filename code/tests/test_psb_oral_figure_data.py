from __future__ import annotations

import unittest

from scripts.build_psb_oral_figure_data import (
    build_panel_c_patching,
    build_panel_d_decision,
)


class PsbOralFigureDataTests(unittest.TestCase):
    def test_panel_c_emits_pending_rows_without_patch_summary(self) -> None:
        cells = [
            {
                "model": "m",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "misdirection": "L3-mis-reality",
                "cell_status": "probe_ready_patch_pending",
            },
            {
                "model": "m",
                "pressure_type": "role_object_decoy",
                "context_target_tokens": "1024",
                "misdirection": "L3-mis-other-agent",
                "cell_status": "probe_blocked",
            },
        ]
        rows = build_panel_c_patching([], cells)
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["surface_family"] for row in rows}, {"story_binding", "description", "random_control"})
        self.assertEqual({row["evidence_tier"] for row in rows}, {"pending_patching"})

    def test_panel_c_maps_surface_families_when_patch_summary_exists(self) -> None:
        patch_rows = [
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "surface": "source",
                "layer": "-4",
                "n": "10",
                "mean_patch_delta_vs_corrupt": "0.5",
                "mean_recovery_fraction": "0.4",
            },
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "surface": "description_last",
                "layer": "-4",
                "n": "10",
                "mean_patch_delta_vs_corrupt": "0.1",
                "mean_recovery_fraction": "0.2",
            },
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "surface": "random_token",
                "layer": "-4",
                "n": "10",
                "mean_patch_delta_vs_corrupt": "0.0",
                "mean_recovery_fraction": "0.0",
            },
        ]
        rows = build_panel_c_patching(patch_rows, [])
        self.assertEqual(
            [row["surface_family"] for row in rows],
            ["story_binding", "description", "random_control"],
        )

    def test_panel_d_includes_paper_decision_and_stage_rows(self) -> None:
        rows = build_panel_d_decision(
            [
                {
                    "stage": "same_length_patching",
                    "status": "pending",
                    "key_count": "0",
                    "paper_claim_boundary": "boundary",
                }
            ],
            {
                "decision": "stage3_pending_patching",
                "paper_position": "oral_shaped_pending_causal_gate",
                "mechanism_cell_count": 0,
                "forbidden_claim": "no mechanism claim",
            },
        )
        self.assertEqual(rows[0]["row_type"], "paper_decision")
        self.assertEqual(rows[0]["status"], "stage3_pending_patching")
        self.assertEqual(rows[1]["stage"], "same_length_patching")


if __name__ == "__main__":
    unittest.main()
