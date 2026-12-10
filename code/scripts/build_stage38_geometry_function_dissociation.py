#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _exact_mcnemar_p(geometry_only: int, causal_only: int) -> float:
    discordant = geometry_only + causal_only
    if discordant == 0:
        return 1.0
    lower = min(geometry_only, causal_only)
    tail = sum(math.comb(discordant, k) for k in range(lower + 1)) / (2**discordant)
    return min(1.0, 2.0 * tail)


def _effect_index(
    directories: list[str], *, raw: bool
) -> dict[tuple[str, str, str, float, str, str], float]:
    index: dict[tuple[str, str, str, float, str, str], float] = {}
    for directory in directories:
        path = Path(directory) / "stage36_typed_contrast_effects.csv"
        for row in _read_csv(path):
            if row["stage36_channel_role"] != "target":
                continue
            if raw:
                if row["stage36_contrast_source"] != "target_checkpoint":
                    continue
                source = row["stage36_delta_source"]
            else:
                source = "intervention"
            key = (
                row["stage34_transport_direction"],
                row["candidate_cell_id"],
                row["layer"],
                float(row["stage36_alpha"]),
                source,
                row["item_id"],
            )
            index[key] = float(row["signed_budget_effect"])
    return index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether held-out geometry alignment predicts causal portability."
    )
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--raw-run-dirs", nargs="+", required=True)
    parser.add_argument("--aligned-run-dirs", nargs="+", required=True)
    parser.add_argument("--shuffled-run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--expected-groups", type=int, default=6)
    parser.add_argument("--min-geometry-success-rate", type=float, default=0.9)
    parser.add_argument("--max-causal-success-rate", type=float, default=0.5)
    parser.add_argument("--max-exact-p", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    geometry_rows = _read_csv(args.geometry)
    geometry = {
        (
            row["transport_direction"],
            row["candidate_cell_id"],
            row["layer"],
            row["item_id"],
        ): row
        for row in geometry_rows
    }
    raw = _effect_index(args.raw_run_dirs, raw=True)
    aligned = _effect_index(args.aligned_run_dirs, raw=False)
    shuffled = _effect_index(args.shuffled_run_dirs, raw=False)
    geometry_direction = {
        "base_basis_to_instruct": "base_to_instruct",
        "instruct_basis_to_base": "instruct_to_base",
    }

    item_rows: list[dict[str, Any]] = []
    aligned_groups = sorted({key[:4] for key in aligned if key[3] == args.alpha})
    for direction, cell, layer, alpha in aligned_groups:
        item_ids = sorted(
            key[-1]
            for key in aligned
            if key[:5] == (direction, cell, layer, alpha, "intervention")
        )
        for item_id in item_ids:
            geometry_row = geometry[
                (geometry_direction[direction], cell, layer, item_id)
            ]
            native = raw[(direction, cell, layer, alpha, "target_checkpoint", item_id)]
            external = raw[(direction, cell, layer, alpha, "source_checkpoint", item_id)]
            aligned_effect = aligned[
                (direction, cell, layer, alpha, "intervention", item_id)
            ]
            shuffled_effect = shuffled[
                (direction, cell, layer, alpha, "intervention", item_id)
            ]
            geometry_success = int(
                float(geometry_row["aligned_relative_error"])
                < float(geometry_row["raw_relative_error"])
                and float(geometry_row["aligned_relative_error"])
                < float(geometry_row["shuffled_relative_error"])
            )
            raw_causal_signed_error = external - native
            aligned_causal_signed_error = aligned_effect - native
            shuffled_causal_signed_error = shuffled_effect - native
            raw_causal_error = abs(raw_causal_signed_error)
            aligned_causal_error = abs(aligned_causal_signed_error)
            shuffled_causal_error = abs(shuffled_causal_signed_error)
            causal_success = int(
                aligned_causal_error < raw_causal_error
                and aligned_causal_error < shuffled_causal_error
            )
            item_rows.append(
                {
                    "transport_direction": direction,
                    "candidate_cell_id": cell,
                    "layer": layer,
                    "alpha": alpha,
                    "item_id": item_id,
                    "raw_geometry_error": float(geometry_row["raw_relative_error"]),
                    "aligned_geometry_error": float(
                        geometry_row["aligned_relative_error"]
                    ),
                    "shuffled_geometry_error": float(
                        geometry_row["shuffled_relative_error"]
                    ),
                    "geometry_success": geometry_success,
                    "raw_causal_error": raw_causal_error,
                    "aligned_causal_error": aligned_causal_error,
                    "shuffled_causal_error": shuffled_causal_error,
                    "raw_causal_signed_error": raw_causal_signed_error,
                    "aligned_causal_signed_error": aligned_causal_signed_error,
                    "shuffled_causal_signed_error": shuffled_causal_signed_error,
                    "causal_success": causal_success,
                    "geometry_only_success": int(geometry_success and not causal_success),
                    "causal_only_success": int(causal_success and not geometry_success),
                }
            )

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in item_rows:
        grouped[
            (row["transport_direction"], row["candidate_cell_id"], row["layer"])
        ].append(row)
    summary_rows: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        geometry_successes = sum(row["geometry_success"] for row in rows)
        causal_successes = sum(row["causal_success"] for row in rows)
        geometry_only = sum(row["geometry_only_success"] for row in rows)
        causal_only = sum(row["causal_only_success"] for row in rows)
        exact_p = _exact_mcnemar_p(geometry_only, causal_only)
        geometry_rate = geometry_successes / len(rows)
        causal_rate = causal_successes / len(rows)
        summary_rows.append(
            {
                "transport_direction": key[0],
                "candidate_cell_id": key[1],
                "layer": key[2],
                "alpha": args.alpha,
                "n_items": len(rows),
                "geometry_successes": geometry_successes,
                "geometry_success_rate": geometry_rate,
                "causal_successes": causal_successes,
                "causal_success_rate": causal_rate,
                "geometry_only_successes": geometry_only,
                "causal_only_successes": causal_only,
                "exact_mcnemar_p": exact_p,
                "geometry_function_dissociation_gate": int(
                    geometry_rate >= args.min_geometry_success_rate
                    and causal_rate <= args.max_causal_success_rate
                    and exact_p <= args.max_exact_p
                ),
            }
        )

    n_groups = len(summary_rows)
    n_passed = sum(row["geometry_function_dissociation_gate"] for row in summary_rows)
    coverage_complete = n_groups == args.expected_groups
    if coverage_complete and n_passed == n_groups:
        decision_name = "stage38_bidirectional_geometry_function_dissociation_validated"
        readiness = "validated_real_bidirectional_dissociation"
    elif n_passed == n_groups and n_groups:
        decision_name = "stage38_directional_geometry_function_dissociation_validated"
        readiness = "validated_real_partial_directional_dissociation"
    else:
        decision_name = "stage38_geometry_function_dissociation_not_uniform"
        readiness = "validated_real_mixed_dissociation"
    decision = {
        "decision": decision_name,
        "readiness": readiness,
        "alpha": args.alpha,
        "n_item_rows": len(item_rows),
        "n_groups": n_groups,
        "expected_groups": args.expected_groups,
        "coverage_complete": coverage_complete,
        "n_dissociation_groups": n_passed,
        "allowed_now": (
            "Held-out Euclidean trajectory alignment is not sufficient for item-stable causal portability in every covered named group."
            if n_passed == n_groups and n_groups
            else "Geometry-function coupling is heterogeneous across the covered named groups."
        ),
        "forbidden_now": "Do not infer that nonlinear, layer-conditional, or downstream-functional alignment is impossible.",
    }
    _write_csv(output_dir / "stage38_geometry_function_items.csv", item_rows)
    _write_csv(output_dir / "stage38_geometry_function_summary.csv", summary_rows)
    (output_dir / "stage38_geometry_function_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    report = [
        "# Geometry-function dissociation audit",
        "",
        f"- Decision: `{decision_name}`",
        f"- Coverage: `{n_groups}/{args.expected_groups}` named groups",
        f"- Dissociation gates: `{n_passed}/{n_groups}`",
        f"- Item rows: `{len(item_rows)}`",
        "",
        "A linear stitch may reduce Euclidean activation error while leaving the residual aligned with a high-gain downstream functional direction. Thus geometric alignment is not sufficient for causal portability; the relevant error is functional, not purely Euclidean.",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
    ]
    (output_dir / "stage38_geometry_function_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
