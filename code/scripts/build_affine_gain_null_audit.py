#!/usr/bin/env python3
"""Test whether checkpoint differences are explained by a scalar affine readout gain."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


PREDICATES = ("reportative", "factive")


def gate_module():
    path = Path(__file__).with_name("build_stage52_independent_saturation_gate.py")
    spec = importlib.util.spec_from_file_location("stage52_gate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def effects(path: str) -> dict[tuple[str, str], float]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return gate_module().topology_effects(rows)


def fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    design = np.column_stack([x, np.ones(len(x))])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(slope), float(intercept)


def bootstrap_gain(values: np.ndarray, rng: np.random.Generator, n: int = 10000) -> tuple[float, float, float]:
    samples = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-scores", required=True)
    parser.add_argument("--target-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    source, target = effects(args.source_scores), effects(args.target_scores)
    items = sorted({item for item, _ in source})
    if items != sorted({item for item, _ in target}):
        raise SystemExit("Source and target item sets differ.")

    records = []
    for fold in range(5):
        test_items = [item for index, item in enumerate(items) if index % 5 == fold]
        train_items = [item for item in items if item not in test_items]
        for predicate in PREDICATES:
            primitive_forms = ("active_unembedded", "passive_unembedded", f"local_{predicate}")
            x_train = np.asarray([source[(item, form)] for item in train_items for form in primitive_forms])
            y_train = np.asarray([target[(item, form)] for item in train_items for form in primitive_forms])
            slope, intercept = fit_affine(x_train, y_train)
            target_mean = float(np.mean([
                target[(item, f"passive_local_{predicate}")] for item in train_items
            ]))
            rotated = test_items[1:] + test_items[:1]
            wrong = "factive" if predicate == "reportative" else "reportative"
            for item, shuffled_item in zip(test_items, rotated):
                active_s = source[(item, "active_unembedded")]
                voice_s = source[(item, "passive_unembedded")]
                local_s = source[(item, f"local_{predicate}")]
                compound_s = source[(item, f"passive_local_{predicate}")]
                residual_s = compound_s - (voice_s + local_s - active_s)
                compound_t = target[(item, f"passive_local_{predicate}")]
                active_t = target[(item, "active_unembedded")]
                voice_t = target[(item, "passive_unembedded")]
                local_t = target[(item, f"local_{predicate}")]
                residual_t = compound_t - (voice_t + local_t - active_t)
                shuffled_compound_s = source[(shuffled_item, f"passive_local_{predicate}")]
                shuffled_residual_s = shuffled_compound_s - (
                    source[(shuffled_item, "passive_unembedded")]
                    + source[(shuffled_item, f"local_{predicate}")]
                    - source[(shuffled_item, "active_unembedded")]
                )
                wrong_residual_s = source[(item, f"passive_local_{wrong}")] - (
                    source[(item, "passive_unembedded")]
                    + source[(item, f"local_{wrong}")]
                    - source[(item, "active_unembedded")]
                )
                pred_compound = slope * compound_s + intercept
                pred_residual = slope * residual_s
                records.append({
                    "fold": fold, "item": item, "predicate": predicate,
                    "slope": slope, "intercept": intercept,
                    "target_compound": compound_t,
                    "aligned_compound_prediction": pred_compound,
                    "intercept_only_compound_prediction": target_mean,
                    "shuffled_compound_prediction": slope * shuffled_compound_s + intercept,
                    "target_residual": residual_t,
                    "aligned_residual_prediction": pred_residual,
                    "zero_residual_prediction": 0.0,
                    "shuffled_residual_prediction": slope * shuffled_residual_s,
                    "wrong_predicate_residual_prediction": slope * wrong_residual_s,
                })

    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    with (output / "affine_gain_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)

    rng = np.random.default_rng(5601)
    summaries = []
    all_gates = []
    for predicate in PREDICATES:
        subset = [row for row in records if row["predicate"] == predicate]
        target_c = np.asarray([row["target_compound"] for row in subset])
        target_r = np.asarray([row["target_residual"] for row in subset])
        aligned_c = np.asarray([row["aligned_compound_prediction"] for row in subset])
        aligned_r = np.asarray([row["aligned_residual_prediction"] for row in subset])
        comparisons = {
            "compound_vs_intercept": np.abs(target_c - np.asarray([row["intercept_only_compound_prediction"] for row in subset])) - np.abs(target_c - aligned_c),
            "compound_vs_shuffled": np.abs(target_c - np.asarray([row["shuffled_compound_prediction"] for row in subset])) - np.abs(target_c - aligned_c),
            "residual_vs_zero": np.abs(target_r) - np.abs(target_r - aligned_r),
            "residual_vs_shuffled": np.abs(target_r - np.asarray([row["shuffled_residual_prediction"] for row in subset])) - np.abs(target_r - aligned_r),
            "residual_vs_wrong_predicate": np.abs(target_r - np.asarray([row["wrong_predicate_residual_prediction"] for row in subset])) - np.abs(target_r - aligned_r),
        }
        summary = {
            "predicate": predicate,
            "mean_slope": float(np.mean([row["slope"] for row in subset])),
            "compound_aligned_mae": float(np.abs(target_c - aligned_c).mean()),
            "residual_aligned_mae": float(np.abs(target_r - aligned_r).mean()),
            "residual_correlation": float(np.corrcoef(target_r, aligned_r)[0, 1]),
        }
        predicate_gates = []
        for label, gain in comparisons.items():
            mean, low, high = bootstrap_gain(gain, rng)
            summary[f"{label}_gain"] = mean
            summary[f"{label}_ci_low"] = low
            summary[f"{label}_ci_high"] = high
            predicate_gates.append(low > 0)
        summary["affine_gain_gate_pass"] = int(all(predicate_gates))
        all_gates.append(all(predicate_gates)); summaries.append(summary)

    with (output / "affine_gain_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    passed = all(all_gates)
    decision = {
        "decision": "affine_readout_gain_supported" if passed else "affine_readout_gain_rejected",
        "n_items": len(items), "n_folds": 5,
        "predicate_gates": {row["predicate"]: bool(row["affine_gain_gate_pass"]) for row in summaries},
        "interpretation": (
            "A primitive-fitted affine checkpoint map predicts held-out compounds and residuals beyond all controls."
            if passed else
            "Checkpoint differences cannot be reduced to a scalar affine readout gain fitted on primitive constructions."
        ),
        "allowed_now": "Use affine gain as a cross-checkpoint explanation." if passed else "Claim downstream composition-shape rewiring beyond amplitude compression.",
        "forbidden_now": "This behavioral transport test does not identify a hidden-state circuit or causal training mechanism.",
    }
    (output / "affine_gain_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
