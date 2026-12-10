#!/usr/bin/env python3
"""Compare additive and saturating accessibility models on Stage-51 compounds."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_stage51_accessibility_budget_gate import (
    ACTIVE_ANALOGUES,
    read_rows,
    topology_effects,
)


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 10000) -> tuple[float, float]:
    sampled = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage50-scores", required=True)
    parser.add_argument("--stage51-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    train = topology_effects(read_rows(args.stage50_scores), "stage50_story_form")
    test = topology_effects(read_rows(args.stage51_scores), "stage51_story_form")
    items = sorted({item for item, _ in test})
    voice = {
        item: train[(item, "passive_unembedded")] - train[(item, "active_unembedded")]
        for item in items
    }
    models = ("no_voice", "additive", "average", "weakest_link", "wrong_max")
    errors = {model: {item: [] for item in items} for model in models}
    records: list[dict[str, object]] = []
    for passive_form, active_form in ACTIVE_ANALOGUES.items():
        form_rows = []
        for item in items:
            actual = test[(item, passive_form)]
            active = train[(item, active_form)]
            passive = train[(item, "passive_unembedded")]
            loo_voice = float(np.mean([voice[other] for other in items if other != item]))
            predictions = {
                "no_voice": active,
                "additive": active + loo_voice,
                "average": 0.5 * (active + passive),
                "weakest_link": min(active, passive),
                "wrong_max": max(active, passive),
            }
            form_rows.append((actual, predictions))
            for model, prediction in predictions.items():
                errors[model][item].append(abs(actual - prediction))
        for model in models:
            actual = np.asarray([row[0] for row in form_rows])
            prediction = np.asarray([row[1][model] for row in form_rows])
            records.append({
                "held_out_form": passive_form,
                "model": model,
                "actual_mean": float(actual.mean()),
                "predicted_mean": float(prediction.mean()),
                "mae": float(np.abs(actual - prediction).mean()),
            })

    item_mae = {
        model: np.asarray([np.mean(errors[model][item]) for item in items])
        for model in models
    }
    rng = np.random.default_rng(5111)
    comparisons = []
    for baseline in ("additive", "no_voice", "average", "wrong_max"):
        gain = item_mae[baseline] - item_mae["weakest_link"]
        low, high = bootstrap(gain, rng)
        comparisons.append({
            "comparison": f"weakest_link_vs_{baseline}",
            "mean_mae_improvement": float(gain.mean()),
            "ci_low": low,
            "ci_high": high,
            "directional_pass": int(low > 0),
        })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stage51_saturation_model_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    with (output / "stage51_saturation_model_comparisons.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader(); writer.writerows(comparisons)
    passes = {row["comparison"]: bool(row["directional_pass"]) for row in comparisons}
    decision = {
        "decision": "stage51_subadditive_saturation_candidate",
        "n_items": len(items),
        "n_compound_forms": len(ACTIVE_ANALOGUES),
        "pooled_mae": {model: float(item_mae[model].mean()) for model in models},
        "comparison_passes": passes,
        "interpretation": "Weakest-link beats additive and no-voice controls, but does not yet beat the average saturation control with a directional CI.",
        "allowed_now": "Use subadditive saturation as the next confirmatory object.",
        "forbidden_now": "Post-hoc Stage50-51 model comparison does not validate a unique min-law or independent generalization.",
    }
    (output / "stage51_saturation_model_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
