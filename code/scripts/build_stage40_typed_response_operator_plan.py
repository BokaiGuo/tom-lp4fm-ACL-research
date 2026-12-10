#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


HELMERT_AXES = {
    "helmert_1": [1.0, -1.0, 0.0, 0.0],
    "helmert_2": [1.0, 1.0, -2.0, 0.0],
    "helmert_3": [1.0, 1.0, 1.0, -3.0],
}


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Stage-40 typed response-operator plan.")
    parser.add_argument("--stage39-plan", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dose-fractions", default="-0.5,-0.25,0.25,0.5")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    doses = [float(value) for value in args.dose_fractions.split(",")]
    source = _read_csv(args.stage39_plan)
    groups: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in source:
        if row["covector_role"] == "target":
            key = (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
            groups[key] = row

    rows: list[dict[str, Any]] = []
    axes: dict[str, list[float] | str] = dict(HELMERT_AXES)
    axes["random_norm_matched"] = "stable_seeded_random"
    for key, source_row in sorted(groups.items()):
        for axis_name, coefficients in axes.items():
            for dose in doses:
                rows.append(
                    {
                        "execution_id": "__".join([*key, axis_name, f"dose_{dose:+.2f}"]),
                        "transport_direction": key[0],
                        "candidate_cell_id": key[1],
                        "layer": key[2],
                        "item_id": key[3],
                        "target_stimulus_id": source_row["target_stimulus_id"],
                        "target_channel": source_row["target_channel"],
                        "target_model": source_row["target_model"],
                        "activation_site": "decoder_layer_final_token_output",
                        "axis_name": axis_name,
                        "axis_role": "simplex_basis" if axis_name.startswith("helmert") else "random_control",
                        "candidate_order": "queried_belief,reality,other_agent,object_distractor",
                        "axis_coefficients_json": json.dumps(coefficients),
                        "dose_fraction_of_native_applied_norm": dose,
                        "response_vector": "centered_typed_logit_change_K_minus_1",
                        "evidence_tier": "planned_real_symmetric_response_operator_audit",
                    }
                )

    _write_csv(output_dir / "stage40_typed_response_operator_plan.csv", rows)
    decision = {
        "decision": "stage40_typed_response_operator_protocol_ready",
        "n_plan_rows": len(rows),
        "n_item_groups": len(groups),
        "n_simplex_axes": len(HELMERT_AXES),
        "n_random_axes": 1,
        "dose_fractions": doses,
        "allowed_now": "Implement a symmetric finite-difference runner that estimates the local typed response operator on held-out items.",
        "forbidden_now": "Plan readiness does not validate a Jacobian, active-set budget mechanism, or causal correction.",
    }
    (output_dir / "stage40_typed_response_operator_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
