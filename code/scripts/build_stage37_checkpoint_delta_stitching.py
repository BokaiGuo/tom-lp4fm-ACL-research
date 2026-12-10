#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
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


def _delta_index(
    plan_rows: list[dict[str, str]], artifact: dict[str, Any]
) -> dict[tuple[str, str, str], tuple[str, Any]]:
    out: dict[tuple[str, str, str], tuple[str, Any]] = {}
    for row in plan_rows:
        if row["stage35_factorial_cell"] != "external_delta_native_basis":
            continue
        execution_id = row["execution_id"]
        if execution_id not in artifact["deltas"]:
            continue
        key = (row["candidate_cell_id"], row["layer"], row["item_id"])
        out[key] = (execution_id, artifact["deltas"][execution_id].float().reshape(-1))
    return out


def _fit_residual_ridge(source: Any, target: Any, ridge: float) -> dict[str, Any]:
    import torch

    gram = source @ source.T
    coefficients = torch.linalg.solve(
        gram + ridge * torch.eye(gram.shape[0], dtype=gram.dtype),
        target - source,
    )
    return {"train_source": source, "coefficients": coefficients}


def _apply_residual_ridge(vector: Any, model: dict[str, Any]) -> Any:
    source = model["train_source"]
    return vector + (vector @ source.T) @ model["coefficients"]


def _cosine(left: Any, right: Any) -> float:
    import torch

    return float(
        torch.nn.functional.cosine_similarity(left.reshape(1, -1), right.reshape(1, -1))[0]
    )


def _relative_error(prediction: Any, target: Any) -> float:
    return float((prediction - target).norm() / target.norm().clamp_min(1e-12))


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _paired_bootstrap_ci(values: list[float], seed: int, draws: int = 10_000) -> tuple[float, float]:
    rng = random.Random(seed)
    n_values = len(values)
    means = [
        sum(values[rng.randrange(n_values)] for _ in range(n_values)) / n_values
        for _ in range(draws)
    ]
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _filter_stage36_plan(
    input_path: str | Path, output_path: Path, heldout_items: set[str]
) -> int:
    rows = _read_csv(input_path)
    allowed_cells = {
        f"external_delta_{contrast}_contrast_alpha_{alpha}"
        for contrast in ("native_target", "native_wrong", "random")
        for alpha in ("1p0", "2p0")
    }
    selected = [
        row
        for row in rows
        if row["item_id"] in heldout_items
        and row["stage36_factorial_cell"] in allowed_cells
    ]
    _write_csv(output_path, selected)
    return len(selected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit held-out checkpoint delta stitching maps and causal artifacts."
    )
    parser.add_argument("--base-artifact", required=True)
    parser.add_argument("--base-plan", required=True)
    parser.add_argument("--instruct-artifact", required=True)
    parser.add_argument("--instruct-plan", required=True)
    parser.add_argument("--stage36-base-to-instruct-plan", required=True)
    parser.add_argument("--stage36-instruct-to-base-plan", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-items", type=int, default=20)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20260730)
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_artifact = torch.load(args.base_artifact, map_location="cpu", weights_only=True)
    instruct_artifact = torch.load(
        args.instruct_artifact, map_location="cpu", weights_only=True
    )
    base_index = _delta_index(_read_csv(args.base_plan), base_artifact)
    instruct_index = _delta_index(_read_csv(args.instruct_plan), instruct_artifact)
    common_keys = sorted(set(base_index) & set(instruct_index))
    if not common_keys:
        raise SystemExit("No matched Base/Instruct deltas found.")
    b2i_stage36_rows = _read_csv(args.stage36_base_to_instruct_plan)
    i2b_stage36_rows = _read_csv(args.stage36_instruct_to_base_plan)
    evaluation_items = {row["item_id"] for row in b2i_stage36_rows} & {
        row["item_id"] for row in i2b_stage36_rows
    }
    if not evaluation_items:
        raise SystemExit("Stage-36 bidirectional plans have no common evaluation items.")

    by_group: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for key in common_keys:
        by_group[(key[0], key[1])].append(key)

    rng = random.Random(args.seed)
    outputs = {
        "base_to_instruct_aligned": {},
        "base_to_instruct_shuffled": {},
        "instruct_to_base_aligned": {},
        "instruct_to_base_shuffled": {},
    }
    geometry_rows: list[dict[str, Any]] = []
    all_heldout_items: set[str] = set()
    split_manifest: list[dict[str, Any]] = []

    for group_index, ((candidate_cell_id, layer), keys) in enumerate(sorted(by_group.items())):
        items = sorted(keys, key=lambda key: key[2])
        test_keys = [key for key in items if key[2] in evaluation_items]
        train_pool = [key for key in items if key[2] not in evaluation_items]
        if len(train_pool) < args.train_items or not test_keys:
            raise ValueError(f"Not enough items for held-out stitching in {(candidate_cell_id, layer)}")
        train_keys = train_pool[: args.train_items]
        all_heldout_items.update(key[2] for key in test_keys)
        for key in train_keys:
            split_manifest.append(
                {"candidate_cell_id": key[0], "layer": key[1], "item_id": key[2], "split": "train"}
            )
        for key in test_keys:
            split_manifest.append(
                {"candidate_cell_id": key[0], "layer": key[1], "item_id": key[2], "split": "heldout"}
            )

        base_train = torch.stack([base_index[key][1] for key in train_keys]).float()
        instruct_train = torch.stack([instruct_index[key][1] for key in train_keys]).float()
        permutation = list(range(len(train_keys)))
        random.Random(args.seed + group_index).shuffle(permutation)
        shuffled_instruct = instruct_train[permutation]

        b2i = _fit_residual_ridge(base_train, instruct_train, args.ridge)
        b2i_shuffled = _fit_residual_ridge(base_train, shuffled_instruct, args.ridge)
        i2b = _fit_residual_ridge(instruct_train, base_train, args.ridge)
        i2b_shuffled = _fit_residual_ridge(shuffled_instruct, base_train, args.ridge)

        for key in test_keys:
            base_execution_id, base_delta = base_index[key]
            instruct_execution_id, instruct_delta = instruct_index[key]
            mapped_b2i = _apply_residual_ridge(base_delta, b2i)
            mapped_b2i_shuffled = _apply_residual_ridge(base_delta, b2i_shuffled)
            mapped_i2b = _apply_residual_ridge(instruct_delta, i2b)
            mapped_i2b_shuffled = _apply_residual_ridge(instruct_delta, i2b_shuffled)
            outputs["base_to_instruct_aligned"][base_execution_id] = mapped_b2i.reshape(1, -1).half()
            outputs["base_to_instruct_shuffled"][base_execution_id] = mapped_b2i_shuffled.reshape(1, -1).half()
            outputs["instruct_to_base_aligned"][instruct_execution_id] = mapped_i2b.reshape(1, -1).half()
            outputs["instruct_to_base_shuffled"][instruct_execution_id] = mapped_i2b_shuffled.reshape(1, -1).half()
            geometry_rows.extend(
                [
                    {
                        "transport_direction": "base_to_instruct",
                        "candidate_cell_id": candidate_cell_id,
                        "layer": layer,
                        "item_id": key[2],
                        "raw_cosine_to_native": _cosine(base_delta, instruct_delta),
                        "aligned_cosine_to_native": _cosine(mapped_b2i, instruct_delta),
                        "shuffled_cosine_to_native": _cosine(mapped_b2i_shuffled, instruct_delta),
                        "raw_relative_error": _relative_error(base_delta, instruct_delta),
                        "aligned_relative_error": _relative_error(mapped_b2i, instruct_delta),
                        "shuffled_relative_error": _relative_error(mapped_b2i_shuffled, instruct_delta),
                    },
                    {
                        "transport_direction": "instruct_to_base",
                        "candidate_cell_id": candidate_cell_id,
                        "layer": layer,
                        "item_id": key[2],
                        "raw_cosine_to_native": _cosine(instruct_delta, base_delta),
                        "aligned_cosine_to_native": _cosine(mapped_i2b, base_delta),
                        "shuffled_cosine_to_native": _cosine(mapped_i2b_shuffled, base_delta),
                        "raw_relative_error": _relative_error(instruct_delta, base_delta),
                        "aligned_relative_error": _relative_error(mapped_i2b, base_delta),
                        "shuffled_relative_error": _relative_error(mapped_i2b_shuffled, base_delta),
                    },
                ]
            )

    for label, deltas in outputs.items():
        source = base_artifact if label.startswith("base_to") else instruct_artifact
        artifact = {
            "format_version": 1,
            "source_model": source["source_model"],
            "stitching_label": label,
            "train_items": args.train_items,
            "ridge": args.ridge,
            "deltas": deltas,
        }
        torch.save(artifact, output_dir / f"stage37_{label}_deltas.pt")

    _write_csv(output_dir / "stage37_stitching_split.csv", split_manifest)
    _write_csv(output_dir / "stage37_heldout_geometry.csv", geometry_rows)
    b2i_plan_rows = _filter_stage36_plan(
        args.stage36_base_to_instruct_plan,
        output_dir / "stage37_base_to_instruct_heldout_causal_plan.csv",
        all_heldout_items,
    )
    i2b_plan_rows = _filter_stage36_plan(
        args.stage36_instruct_to_base_plan,
        output_dir / "stage37_instruct_to_base_heldout_causal_plan.csv",
        all_heldout_items,
    )

    summary_rows: list[dict[str, Any]] = []
    grouped_geometry: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in geometry_rows:
        grouped_geometry[
            (row["transport_direction"], row["candidate_cell_id"], row["layer"])
        ].append(row)
    for key, rows in sorted(grouped_geometry.items()):
        cosine_advantages = [
            row["aligned_cosine_to_native"] - row["shuffled_cosine_to_native"]
            for row in rows
        ]
        error_reductions = [
            row["shuffled_relative_error"] - row["aligned_relative_error"]
            for row in rows
        ]
        group_seed = args.seed + len(summary_rows)
        cosine_ci = _paired_bootstrap_ci(cosine_advantages, group_seed)
        error_ci = _paired_bootstrap_ci(error_reductions, group_seed + 1000)
        summary_rows.append(
            {
                "transport_direction": key[0],
                "candidate_cell_id": key[1],
                "layer": key[2],
                "n_heldout": len(rows),
                "mean_raw_cosine": sum(row["raw_cosine_to_native"] for row in rows) / len(rows),
                "mean_aligned_cosine": sum(row["aligned_cosine_to_native"] for row in rows) / len(rows),
                "mean_shuffled_cosine": sum(row["shuffled_cosine_to_native"] for row in rows) / len(rows),
                "mean_raw_relative_error": sum(row["raw_relative_error"] for row in rows) / len(rows),
                "mean_aligned_relative_error": sum(row["aligned_relative_error"] for row in rows) / len(rows),
                "mean_shuffled_relative_error": sum(row["shuffled_relative_error"] for row in rows) / len(rows),
                "aligned_minus_shuffled_cosine": sum(cosine_advantages) / len(rows),
                "aligned_minus_shuffled_cosine_p025": cosine_ci[0],
                "aligned_minus_shuffled_cosine_p975": cosine_ci[1],
                "shuffled_minus_aligned_error": sum(error_reductions) / len(rows),
                "shuffled_minus_aligned_error_p025": error_ci[0],
                "shuffled_minus_aligned_error_p975": error_ci[1],
                "paired_specificity_gate": int(cosine_ci[0] > 0.0 and error_ci[0] > 0.0),
            }
        )
    _write_csv(output_dir / "stage37_heldout_geometry_summary.csv", summary_rows)
    decision = {
        "decision": "stage37_heldout_delta_stitching_artifacts_built",
        "n_groups": len(by_group),
        "n_geometry_rows": len(geometry_rows),
        "n_unique_heldout_items": len(all_heldout_items),
        "base_to_instruct_causal_rows": b2i_plan_rows,
        "instruct_to_base_causal_rows": i2b_plan_rows,
        "heldout_geometry_specificity_rows_passed": sum(
            row["paired_specificity_gate"] for row in summary_rows
        ),
        "heldout_geometry_summary_rows": len(summary_rows),
        "allowed_now": "Use held-out geometry to test whether a paired linear gauge improves delta alignment.",
        "forbidden_now": "Geometry rescue alone is not causal transport rescue; run aligned and shuffled artifacts through typed-contrast intervention.",
    }
    (output_dir / "stage37_stitching_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
