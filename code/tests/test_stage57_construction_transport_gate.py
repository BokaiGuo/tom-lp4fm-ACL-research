import csv
import json
import subprocess
import sys
from pathlib import Path


def test_stage57_gate_uses_item_clusters_and_requires_two_layers(tmp_path: Path):
    scores = tmp_path / "scores.csv"
    fields = [
        "transport_group_id", "crossed_item_id", "pressure_type", "predicate",
        "length", "layer", "control", "margin_gain", "transport_error",
        "argmax_success", "post_margin",
    ]
    controls = ["aligned", "item_shuffled", "wrong_channel", "norm_matched_random", "zero"]
    with scores.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in range(24):
            for group_index in range(12):
                group = f"item-{item}__group-{group_index}"
                for layer in (-8, -4, -1):
                    for control in controls:
                        # Two layers have a strict aligned advantage; the final
                        # layer deliberately does not.
                        aligned_wins = layer in (-8, -4)
                        error = 0.0 if control == "aligned" and aligned_wins else 2.0
                        writer.writerow({
                            "transport_group_id": group,
                            "crossed_item_id": f"item-{item}",
                            "pressure_type": "joint_conflict",
                            "predicate": "reportative",
                            "length": 1024,
                            "layer": layer,
                            "control": control,
                            "margin_gain": 1.0 if control == "aligned" else 0.0,
                            "transport_error": error,
                            "argmax_success": int(control == "aligned"),
                            "post_margin": 1.0 if control == "aligned" else 0.0,
                        })

    output = tmp_path / "audit"
    subprocess.run(
        [
            sys.executable,
            "scripts/build_stage57_construction_transport_gate.py",
            "--scores", str(scores),
            "--output-dir", str(output),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    decision = json.loads((output / "stage57_transport_decision.json").read_text())
    assert decision["decision"] == "stage57_typed_controller_transport_gate_passed"
    assert decision["n_independent_items"] == 24
    assert decision["passing_layers"] == [-8, -4]
    assert decision["layerwise_item_clustered_error_reduction"]["-1"][
        "response_reconstruction_gate"
    ] is False
