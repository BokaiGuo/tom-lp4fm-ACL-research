from __future__ import annotations

import csv
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from scripts.build_stage3_oral_evidence_pack import _cell_rows, _stage_rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Stage3OralEvidencePackTests(unittest.TestCase):
    def test_probe_ready_patch_pending_is_not_mechanism_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            promotion = root / "promotion.csv"
            metrics = root / "metrics.json"
            hard = root / "hard.csv"
            patch = root / "missing_patch.csv"
            verdict = root / "missing_verdict.json"
            _write_csv(
                promotion,
                [
                    {
                        "model": "model-a",
                        "pressure_type": "object_decoy",
                        "context_target_tokens": "1024",
                        "misdirection": "L3-mis-reality",
                        "target_channel": "reality_rate",
                        "target_channel_rate": 0.4,
                        "target_rate_delta_vs_l3": 0.3,
                        "max_offtarget_channel_rate": 0.1,
                        "promotion_decision": "mechanism_candidate",
                    }
                ],
            )
            metrics.write_text(
                json.dumps(
                    {
                        "test_accuracy_minus_shuffled": 0.25,
                        "probe": {"test_accuracy": 0.8},
                    }
                ),
                encoding="utf-8",
            )
            _write_csv(
                hard,
                [
                    {
                        "probe": "role_coded_probe",
                        "pressure_type": "object_decoy",
                        "info_level": "L1",
                        "context_target_tokens": "1024",
                        "mean_source_minus_target_margin": "-1.0",
                        "mean_source_probability": "0.20",
                    },
                    {
                        "probe": "role_coded_probe",
                        "pressure_type": "object_decoy",
                        "info_level": "L3",
                        "context_target_tokens": "1024",
                        "mean_source_minus_target_margin": "1.0",
                        "mean_source_probability": "0.70",
                    },
                    {
                        "probe": "role_coded_probe",
                        "pressure_type": "object_decoy",
                        "info_level": "L3-mis-reality",
                        "context_target_tokens": "1024",
                        "mean_source_minus_target_margin": "0.8",
                        "mean_source_probability": "0.62",
                    },
                    {
                        "probe": "shuffled_label_control",
                        "pressure_type": "object_decoy",
                        "info_level": "L1",
                        "context_target_tokens": "1024",
                        "mean_source_minus_target_margin": "0.1",
                        "mean_source_probability": "0.55",
                    },
                    {
                        "probe": "shuffled_label_control",
                        "pressure_type": "object_decoy",
                        "info_level": "L3",
                        "context_target_tokens": "1024",
                        "mean_source_minus_target_margin": "0.2",
                        "mean_source_probability": "0.56",
                    },
                    {
                        "probe": "shuffled_label_control",
                        "pressure_type": "object_decoy",
                        "info_level": "L3-mis-reality",
                        "context_target_tokens": "1024",
                        "mean_source_minus_target_margin": "0.3",
                        "mean_source_probability": "0.57",
                    },
                ],
            )
            args = Namespace(
                promotion_csv=str(promotion),
                model_label="model-a",
                probe_metrics=str(metrics),
                hard_probe_summary=str(hard),
                patch_summary=str(patch),
                verdict_json=str(verdict),
                min_probe_selectivity=0.10,
                min_adjusted_l3_l1_lift=0.20,
                min_l3_source_probability=0.55,
                max_mis_source_probability_shift=0.20,
                min_story_vs_random_delta=0.20,
                min_story_vs_description_delta=0.05,
                max_random_recovery=0.30,
            )
            cells = _cell_rows(args)
            self.assertEqual(cells[0]["cell_status"], "probe_ready_patch_pending")
            stages = _stage_rows(args, cells)
            stage_status = {row["stage"]: row["status"] for row in stages}
            self.assertEqual(stage_status["same_length_patching"], "pending")
            self.assertEqual(
                stage_status["stage3_verdict"], "pending_patching_or_verdict"
            )

    def test_probe_blocked_missing_patch_does_not_keep_patching_pending(self) -> None:
        cells = [
            {
                "cell_status": "patch_blocked",
                "cell_probe_pass": 1,
                "patch_available": 1,
                "global_probe_status": "pass",
            },
            {
                "cell_status": "probe_blocked",
                "cell_probe_pass": 0,
                "patch_available": 0,
                "global_probe_status": "pass",
            },
        ]
        args = Namespace(verdict_json="missing.json")
        stages = _stage_rows(args, cells)
        stage_status = {row["stage"]: row["status"] for row in stages}

        self.assertEqual(stage_status["same_length_patching"], "completed")


if __name__ == "__main__":
    unittest.main()
