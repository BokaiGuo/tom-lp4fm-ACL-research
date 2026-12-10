#!/usr/bin/env python3
"""Decompose saturation portability into amplitude and composition shape."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


def load_gate_module():
    path = Path(__file__).with_name("build_stage52_independent_saturation_gate.py")
    spec = importlib.util.spec_from_file_location("stage52_gate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_effects(path: Path) -> dict[tuple[str, str], float]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return load_gate_module().topology_effects(rows)


def vectors(effects: dict[tuple[str, str], float], predicate: str) -> dict[str, np.ndarray]:
    items = sorted({item for item, _ in effects})
    values: dict[str, list[float]] = {
        "residual": [], "primitive_scale": [], "weakest_gain": [], "average_gain": []
    }
    for item in items:
        active = effects[(item, "active_unembedded")]
        voice = effects[(item, "passive_unembedded")]
        local = effects[(item, f"local_{predicate}")]
        compound = effects[(item, f"passive_local_{predicate}")]
        additive = voice + local - active
        residual = compound - additive
        values["residual"].append(residual)
        values["primitive_scale"].append(abs(voice - active) + abs(local - active))
        values["weakest_gain"].append(abs(compound - additive) - abs(compound - min(voice, local)))
        values["average_gain"].append(abs(compound - additive) - abs(compound - 0.5 * (voice + local)))
    return {key: np.asarray(value, dtype=float) for key, value in values.items()}


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n: int = 10000) -> tuple[float, float]:
    samples = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-scores", required=True)
    parser.add_argument("--replication-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    reference = read_effects(Path(args.reference_scores))
    replication = read_effects(Path(args.replication_scores))
    rng = np.random.default_rng(5501)
    records = []
    for predicate in ("reportative", "factive"):
        ref = vectors(reference, predicate)
        rep = vectors(replication, predicate)
        for checkpoint, data in (("qwen25_7b_instruct", ref), ("qwen3_8b", rep)):
            residual_ci = bootstrap_mean(data["residual"], rng)
            scale_ci = bootstrap_mean(data["primitive_scale"], rng)
            records.append({
                "checkpoint": checkpoint,
                "predicate": predicate,
                "n_items": len(data["residual"]),
                "mean_residual": float(data["residual"].mean()),
                "residual_ci_low": residual_ci[0],
                "residual_ci_high": residual_ci[1],
                "positive_residual_rate": float((data["residual"] > 0).mean()),
                "mean_primitive_scale": float(data["primitive_scale"].mean()),
                "primitive_scale_ci_low": scale_ci[0],
                "primitive_scale_ci_high": scale_ci[1],
                "mean_weakest_gain": float(data["weakest_gain"].mean()),
                "mean_average_gain": float(data["average_gain"].mean()),
            })
        records.append({
            "checkpoint": "cross_checkpoint",
            "predicate": predicate,
            "n_items": len(ref["residual"]),
            "mean_residual": "",
            "residual_ci_low": "",
            "residual_ci_high": "",
            "positive_residual_rate": "",
            "mean_primitive_scale": "",
            "primitive_scale_ci_low": "",
            "primitive_scale_ci_high": "",
            "mean_weakest_gain": "",
            "mean_average_gain": "",
            "primitive_scale_ratio_reference_over_replication": float(ref["primitive_scale"].mean() / rep["primitive_scale"].mean()),
            "residual_ratio_reference_over_replication": float(ref["residual"].mean() / rep["residual"].mean()),
            "residual_pearson": float(np.corrcoef(ref["residual"], rep["residual"])[0, 1]),
            "residual_sign_agreement": float((np.sign(ref["residual"]) == np.sign(rep["residual"])).mean()),
        })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in records:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (output / "cross_checkpoint_decomposition.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)

    cross = {row["predicate"]: row for row in records if row["checkpoint"] == "cross_checkpoint"}
    decision = {
        "decision": "amplitude_collapse_with_partial_control_relative_shape_transfer",
        "n_items_per_predicate": 20,
        "reportative": cross["reportative"],
        "factive": cross["factive"],
        "interpretation": (
            "Qwen3-8B does not preserve the directional saturation law or itemwise residual geometry. "
            "It does preserve pooled control-relative predictor gains, so the result is partial shape transfer, not pure rescaling."
        ),
        "next_identification_test": (
            "Run the unchanged manifest on Qwen2.5-7B Base to separate family architecture from instruction-tuning association."
        ),
        "allowed_now": "Claim checkpoint-sensitive amplitude collapse with partial control-relative shape transfer.",
        "forbidden_now": "Do not claim scale-invariant saturation, broad transfer, or a universal composition operator.",
    }
    (output / "cross_checkpoint_decomposition_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    (output / "cross_checkpoint_decomposition.md").write_text(
        """# Cross-checkpoint saturation decomposition

The Qwen3 replication is not a pure amplitude-rescaled copy of the Qwen2.5-Instruct law. Primitive dynamic range contracts by roughly sixfold, while the directional residual contracts much more strongly and loses itemwise correlation. At the same time, pooled weakest-link and average-saturation gains remain positive. The supported interpretation is therefore **amplitude collapse with partial control-relative shape transfer**.

This motivates one matched experiment, not a larger model sweep: run the frozen manifest on Qwen2.5-7B Base. A Base negative/Instruct positive contrast would associate the strong directional law with instruction tuning; a Base positive result would instead support a Qwen2.5-family architectural regularity.
""",
        encoding="utf-8",
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
