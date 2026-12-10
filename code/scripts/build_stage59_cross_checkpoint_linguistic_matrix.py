#!/usr/bin/env python3
"""Consolidate frozen Stage-48 typed-topology results across checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


AXES = (
    "description_order",
    "coreference_pronoun_ambiguity",
    "negation_evidential_wording",
)


def read_csv(path: str) -> dict[str, dict[str, str]]:
    with open(path, encoding="utf-8") as handle:
        return {row["linguistic_axis"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--focal", required=True)
    parser.add_argument("--qwen3")
    parser.add_argument("--qwen25-base", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    sources = {
        "focal": read_csv(args.focal),
        "qwen25_base": read_csv(args.qwen25_base),
    }
    models = [("Qwen2.5-7B-Instruct", "focal")]
    if args.qwen3:
        sources["qwen3"] = read_csv(args.qwen3)
        models.append(("Qwen3-8B", "qwen3"))
    models.append(("Qwen2.5-7B Base", "qwen25_base"))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    pass_counts: dict[str, int] = {}
    for model, key in models:
        passed = 0
        for axis in AXES:
            source = sources[key][axis]
            axis_pass = int(source["confirmatory_axis_pass"])
            passed += axis_pass
            rows.append(
                {
                    "model": model,
                    "linguistic_axis": axis,
                    "n_worlds": int(source["n_crossed_items"]),
                    "mean_joint_minus_average_single": float(source["mean_composite_minus_single"]),
                    "ci_low": float(source["ci_low"]),
                    "ci_high": float(source["ci_high"]),
                    "interaction_1024": float(source["interaction_1024"]),
                    "interaction_2048": float(source["interaction_2048"]),
                    "preregistered_direction": int(source["preregistered_direction"]),
                    "axis_pass": axis_pass,
                }
            )
        pass_counts[model] = passed

    with (out / "stage59_cross_checkpoint_linguistic_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    decision = {
        "decision": ("stage59_three_checkpoint_linguistic_matrix_complete"
                     if args.qwen3 else "stage59_two_checkpoint_linguistic_matrix_partial_local_assets"),
        "complete": bool(args.qwen3),
        "models": [model for model, _ in models],
        "missing_checkpoint": None if args.qwen3 else "Qwen3-8B weights absent locally",
        "axes": list(AXES),
        "confirmatory_axes_passed_by_model": pass_counts,
        "allowed_now": ("Report the three-checkpoint typed-arbitration matrix and distinguish its transfer pattern from compound-composition transfer."
                        if args.qwen3 else "Report the focal-versus-base typed-arbitration comparison as a partial local-asset result."),
        "forbidden_now": "Three Qwen checkpoints do not establish broad model-family generality; the Llama typed-axis matrix was not run because its cleaned model copy is unavailable.",
    }
    (out / "stage59_cross_checkpoint_linguistic_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
