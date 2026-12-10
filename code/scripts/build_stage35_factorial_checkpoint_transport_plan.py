#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


FACTORIAL_CELLS = (
    ("native_delta_native_basis", "target_checkpoint", "target_checkpoint", 0, 0),
    ("native_delta_external_basis", "target_checkpoint", "source_checkpoint", 0, 1),
    ("external_delta_native_basis", "source_checkpoint", "target_checkpoint", 1, 0),
    ("external_delta_external_basis", "source_checkpoint", "source_checkpoint", 1, 1),
    ("external_delta_wrong_channel_basis", "source_checkpoint", "wrong_channel", 1, 1),
    ("external_delta_random_basis", "source_checkpoint", "random", 1, 0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-35 2x2 checkpoint transport plan.")
    parser.add_argument("--stage34-plan", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    stage34_rows = _read_csv(args.stage34_plan)
    source_rows = [row for row in stage34_rows if row.get("stage34_basis_role") == "native_target"]
    wrong_channels = {
        (row["candidate_cell_id"], row["item_id"], row["layer"]): row["control_source_channel"]
        for row in stage34_rows
        if row.get("stage34_basis_role") == "external_wrong_channel"
    }
    rows: list[dict[str, Any]] = []
    for source in source_rows:
        for factorial_cell, delta_source, basis_source, external_delta, external_basis in FACTORIAL_CELLS:
            row: dict[str, Any] = dict(source)
            if basis_source == "wrong_channel":
                wrong_channel = wrong_channels.get(
                    (source["candidate_cell_id"], source["item_id"], source["layer"]), ""
                )
                if not wrong_channel:
                    raise ValueError(
                        "Missing Stage-34 wrong-channel match for "
                        f"{source['candidate_cell_id']} / {source['item_id']} / layer {source['layer']}"
                    )
                row["control_source_channel"] = wrong_channel
            row.update(
                {
                    "protocol_stage": "stage35_factorial_checkpoint_transport",
                    "execution_id": (
                        f"{source['candidate_cell_id']}__{source['item_id']}__stage35_{factorial_cell}"
                        f"__layer{source['layer']}__{source['stage34_transport_direction']}"
                    ),
                    "arm": factorial_cell,
                    "control_role": (
                        "factorial_candidate"
                        if factorial_cell in {
                            "native_delta_native_basis",
                            "native_delta_external_basis",
                            "external_delta_native_basis",
                            "external_delta_external_basis",
                        }
                        else "factorial_negative_control"
                    ),
                    "stage35_factorial_cell": factorial_cell,
                    "stage35_delta_source": delta_source,
                    "stage35_basis_source": basis_source,
                    "stage35_requires_external_delta": external_delta,
                    "stage35_requires_external_basis": external_basis,
                    "stage35_delta_source_model": (
                        source["stage34_basis_source_model"]
                        if delta_source == "source_checkpoint"
                        else source["stage34_target_model"]
                    ),
                    "stage35_basis_source_model": (
                        source["stage34_basis_source_model"]
                        if basis_source == "source_checkpoint"
                        else source["stage34_target_model"]
                        if basis_source == "target_checkpoint"
                        else basis_source
                    ),
                    "evidence_tier": "execution_plan_not_run",
                }
            )
            rows.append(row)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "stage35_factorial_checkpoint_transport_plan.csv"
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with plan_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        cell: sum(row["stage35_factorial_cell"] == cell for row in rows)
        for cell, *_rest in FACTORIAL_CELLS
    }
    decision = {
        "decision": "stage35_factorial_checkpoint_transport_plan_ready",
        "n_rows": len(rows),
        "n_base_rows": len(source_rows),
        "n_wrong_channel_matches": len(wrong_channels),
        "factorial_cell_counts": counts,
        "estimands": {
            "delta_source_main_effect": "external-delta mean minus native-delta mean across basis sources",
            "basis_source_main_effect": "external-basis mean minus native-basis mean across delta sources",
            "delta_basis_interaction": "difference-in-differences across delta and basis source",
        },
        "allowed_now": "Use Stage-35 to distinguish representation rewiring, readout-interface rewiring, and joint checkpoint coadaptation.",
        "forbidden_now": "The plan alone is not evidence for any rewiring mechanism.",
    }
    (output_dir / "stage35_factorial_checkpoint_transport_plan.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
