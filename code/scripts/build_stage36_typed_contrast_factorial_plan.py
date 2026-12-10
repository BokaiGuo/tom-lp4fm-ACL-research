#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-36 typed contrast factorial plan.")
    parser.add_argument("--stage35-plan", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--items-per-row", type=int, default=20)
    parser.add_argument("--alphas", default="1.0,2.0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage35_rows = _read_csv(args.stage35_plan)
    by_key: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in stage35_rows:
        key = (row["candidate_cell_id"], row["item_id"], row["layer"])
        by_key[key][row["stage35_factorial_cell"]] = row
    selected_keys: list[tuple[str, str, str]] = []
    grouped_keys: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for key in by_key:
        grouped_keys[(key[0], key[2])].append(key)
    for group in sorted(grouped_keys):
        selected_keys.extend(sorted(grouped_keys[group], key=lambda key: key[1])[: args.items_per_row])
    alphas = [float(value.strip()) for value in args.alphas.split(",") if value.strip()]
    rows: list[dict[str, Any]] = []
    for key in selected_keys:
        arms = by_key[key]
        base = arms["native_delta_native_basis"]
        external_delta_id = arms["external_delta_native_basis"]["execution_id"]
        wrong_channel = arms["external_delta_wrong_channel_basis"]["control_source_channel"]
        if not wrong_channel:
            raise ValueError(f"Missing wrong channel for {key}")
        source_model = base["stage34_basis_source_model"]
        target_model = base["stage34_target_model"]
        for alpha in alphas:
            alpha_label = str(alpha).replace(".", "p")
            for delta_source in ("target_checkpoint", "source_checkpoint"):
                delta_label = "native" if delta_source == "target_checkpoint" else "external"
                for contrast_source in ("target_checkpoint", "source_checkpoint"):
                    contrast_label = "native" if contrast_source == "target_checkpoint" else "external"
                    for channel_role, channel in (
                        ("target", base["target_channel"]),
                        ("wrong", wrong_channel),
                    ):
                        row = dict(base)
                        cell = f"{delta_label}_delta_{contrast_label}_{channel_role}_contrast_alpha_{alpha_label}"
                        row.update(
                            {
                                "protocol_stage": "stage36_typed_contrast_factorial",
                                "execution_id": (
                                    f"{base['candidate_cell_id']}__{base['item_id']}__stage36_{cell}"
                                    f"__layer{base['layer']}__{base['stage34_transport_direction']}"
                                ),
                                "arm": cell,
                                "control_role": "typed_contrast_candidate" if channel_role == "target" else "same_delta_wrong_channel_control",
                                "stage36_factorial_cell": cell,
                                "stage36_delta_source": delta_source,
                                "stage36_contrast_source": contrast_source,
                                "stage36_channel_role": channel_role,
                                "stage36_contrast_channel": channel,
                                "stage36_alpha": alpha,
                                "stage36_requires_external_delta": int(delta_source == "source_checkpoint"),
                                "stage36_requires_external_contrast": int(contrast_source == "source_checkpoint"),
                                "stage36_external_delta_execution_id": external_delta_id,
                                "stage36_delta_source_model": source_model if delta_source == "source_checkpoint" else target_model,
                                "stage36_contrast_source_model": source_model if contrast_source == "source_checkpoint" else target_model,
                                "control_source_channel": wrong_channel,
                                "evidence_tier": "execution_plan_not_run",
                            }
                        )
                        rows.append(row)
                random_cell = f"{delta_label}_delta_random_contrast_alpha_{alpha_label}"
                row = dict(base)
                row.update(
                    {
                        "protocol_stage": "stage36_typed_contrast_factorial",
                        "execution_id": (
                            f"{base['candidate_cell_id']}__{base['item_id']}__stage36_{random_cell}"
                            f"__layer{base['layer']}__{base['stage34_transport_direction']}"
                        ),
                        "arm": random_cell,
                        "control_role": "same_delta_random_contrast_control",
                        "stage36_factorial_cell": random_cell,
                        "stage36_delta_source": delta_source,
                        "stage36_contrast_source": "random",
                        "stage36_channel_role": "random",
                        "stage36_contrast_channel": "",
                        "stage36_alpha": alpha,
                        "stage36_requires_external_delta": int(delta_source == "source_checkpoint"),
                        "stage36_requires_external_contrast": 0,
                        "stage36_external_delta_execution_id": external_delta_id,
                        "stage36_delta_source_model": source_model if delta_source == "source_checkpoint" else target_model,
                        "stage36_contrast_source_model": "random",
                        "control_source_channel": wrong_channel,
                        "evidence_tier": "execution_plan_not_run",
                    }
                )
                rows.append(row)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "stage36_typed_contrast_factorial_plan.csv"
    _write_csv(plan_path, rows)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["stage36_factorial_cell"]] += 1
    decision = {
        "decision": "stage36_typed_contrast_factorial_plan_ready",
        "n_selected_item_layer_rows": len(selected_keys),
        "n_rows": len(rows),
        "alphas": alphas,
        "factorial_cell_counts": dict(sorted(counts.items())),
        "mother_object": "same-delta one-vs-rest typed answer contrast under checkpoint transport",
        "allowed_now": "Use this plan to separate activation-trajectory rewiring, typed contrast rewiring, and their interaction.",
        "forbidden_now": "The plan alone is not evidence for typed causal answer control.",
    }
    (output_dir / "stage36_typed_contrast_factorial_plan.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
