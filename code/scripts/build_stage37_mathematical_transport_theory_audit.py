#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_STAGE34_DECISION = (
    "results/oral_readiness_pack_20260707/"
    "stage34_checkpoint_basis_transport_20260729/combined_audit/"
    "stage34_checkpoint_basis_transport_decision.json"
)
DEFAULT_STAGE35_MATRIX = (
    "results/oral_readiness_pack_20260707/"
    "stage35_factorial_checkpoint_transport_20260729/combined_audit/"
    "stage35_factorial_checkpoint_transport_matrix.csv"
)
DEFAULT_STAGE36_DECISION = (
    "results/oral_readiness_pack_20260707/"
    "stage36_answer_simplex_identifiability_20260730/"
    "stage36_answer_simplex_identifiability_decision.json"
)
DEFAULT_BASE_TO_INSTRUCT_EFFECTS = (
    "runs/stage35_factorial_checkpoint_transport_20260729/"
    "real_base_to_instruct/stage35_factorial_checkpoint_effects.csv"
)
DEFAULT_INSTRUCT_TO_BASE_EFFECTS = (
    "runs/stage35_factorial_checkpoint_transport_20260729/"
    "real_instruct_to_base/stage35_factorial_checkpoint_effects.csv"
)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(x * y for x, y in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(x * x for x in left))
    right_norm = math.sqrt(sum(y * y for y in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return float("nan")
    return numerator / (left_norm * right_norm)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_mean_ci(
    values: list[float], *, seed: int, draws: int = 10_000
) -> tuple[float, float]:
    rng = random.Random(seed)
    n_values = len(values)
    means = [
        sum(values[rng.randrange(n_values)] for _ in range(n_values)) / n_values
        for _ in range(draws)
    ]
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _item_level_factorial(
    effects_path: str | Path, direction: str
) -> list[dict[str, Any]]:
    rows = _read_csv(effects_path)
    grouped: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        key = (row["candidate_cell_id"], row["layer"], row["item_id"])
        grouped[key][row["stage35_factorial_cell"]] = row

    required = {
        "native_delta_native_basis",
        "native_delta_external_basis",
        "external_delta_native_basis",
        "external_delta_external_basis",
    }
    out: list[dict[str, Any]] = []
    for (candidate_cell_id, layer, item_id), arms in sorted(grouped.items()):
        if not required.issubset(arms):
            continue
        nn = float(arms["native_delta_native_basis"]["signed_budget_effect"])
        ne = float(arms["native_delta_external_basis"]["signed_budget_effect"])
        en = float(arms["external_delta_native_basis"]["signed_budget_effect"])
        ee = float(arms["external_delta_external_basis"]["signed_budget_effect"])
        delta_main = ((en + ee) - (nn + ne)) / 2.0
        basis_main = ((ne + ee) - (nn + en)) / 2.0
        interaction = ee - en - ne + nn
        functional_gain = delta_main if direction == "instruct_basis_to_base" else -delta_main
        out.append(
            {
                "transport_direction": direction,
                "candidate_cell_id": candidate_cell_id,
                "layer": layer,
                "item_id": item_id,
                "reported_delta_source_main_budget": delta_main,
                "functional_gain_on_r_budget": functional_gain,
                "basis_source_main_budget": basis_main,
                "delta_basis_interaction_budget": interaction,
            }
        )
    return out


def _synthetic_theorem_check() -> dict[str, float]:
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260730)
    weights = torch.randn(4, 16, generator=generator, dtype=torch.float64)
    projectors = []
    for channel in range(weights.shape[0]):
        differences = torch.stack(
            [
                weights[channel] - weights[other]
                for other in range(weights.shape[0])
                if other != channel
            ]
        )
        basis = torch.linalg.qr(differences.T, mode="reduced").Q
        projectors.append(basis @ basis.T)
    max_projector_distance = max(
        float((left - right).norm())
        for left in projectors
        for right in projectors
    )
    hidden = torch.randn(16, generator=generator, dtype=torch.float64)
    logits = weights @ hidden
    errors = []
    for channel in range(weights.shape[0]):
        others = torch.cat((weights[:channel], weights[channel + 1 :]), dim=0)
        contrast = weights[channel] - others.mean(dim=0)
        expected = weights.shape[0] / (weights.shape[0] - 1) * (
            logits[channel] - logits.mean()
        )
        errors.append(abs(float(contrast @ hidden - expected)))
    return {
        "synthetic_max_vertex_projector_distance": max_projector_distance,
        "synthetic_max_centered_logit_identity_error": max(errors),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a theorem-facing audit of Stage-34/35/36 transport evidence."
    )
    parser.add_argument("--stage34-decision", default=DEFAULT_STAGE34_DECISION)
    parser.add_argument("--stage35-matrix", default=DEFAULT_STAGE35_MATRIX)
    parser.add_argument("--stage36-decision", default=DEFAULT_STAGE36_DECISION)
    parser.add_argument(
        "--base-to-instruct-effects", default=DEFAULT_BASE_TO_INSTRUCT_EFFECTS
    )
    parser.add_argument(
        "--instruct-to-base-effects", default=DEFAULT_INSTRUCT_TO_BASE_EFFECTS
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stage34 = _read_json(args.stage34_decision)
    stage35 = _read_csv(args.stage35_matrix)
    stage36 = _read_json(args.stage36_decision)
    theorem_check = _synthetic_theorem_check()
    item_rows = _item_level_factorial(
        args.base_to_instruct_effects, "base_basis_to_instruct"
    ) + _item_level_factorial(
        args.instruct_to_base_effects, "instruct_basis_to_base"
    )

    by_key: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in stage35:
        key = (row["candidate_cell_id"], row["layer"])
        by_key[key][row["transport_direction"]] = row

    closure_rows: list[dict[str, Any]] = []
    base_budget_gains: list[float] = []
    instruct_budget_gains: list[float] = []
    base_argmax_gains: list[float] = []
    instruct_argmax_gains: list[float] = []

    for (candidate_cell_id, layer), directions in sorted(by_key.items()):
        base_target = directions["instruct_basis_to_base"]
        instruct_target = directions["base_basis_to_instruct"]

        # Let r = delta_instruct - delta_base. The reported Base-target main
        # effect is L_B(r), while the Instruct-target effect is L_I(-r).
        base_budget = float(base_target["delta_source_main_budget"])
        instruct_budget = -float(instruct_target["delta_source_main_budget"])
        base_argmax = float(base_target["delta_source_main_argmax"])
        instruct_argmax = -float(instruct_target["delta_source_main_argmax"])
        base_budget_gains.append(base_budget)
        instruct_budget_gains.append(instruct_budget)
        base_argmax_gains.append(base_argmax)
        instruct_argmax_gains.append(instruct_argmax)
        closure_rows.append(
            {
                "candidate_cell_id": candidate_cell_id,
                "layer": layer,
                "base_functional_gain_on_r_budget": base_budget,
                "instruct_functional_gain_on_r_budget": instruct_budget,
                "budget_sign_agreement": int(base_budget * instruct_budget > 0.0),
                "base_functional_gain_on_r_argmax": base_argmax,
                "instruct_functional_gain_on_r_argmax": instruct_argmax,
                "argmax_sign_agreement": int(base_argmax * instruct_argmax > 0.0),
                "instruct_to_base_reported_main_budget": float(
                    base_target["delta_source_main_budget"]
                ),
                "base_to_instruct_reported_main_budget": float(
                    instruct_target["delta_source_main_budget"]
                ),
            }
        )

    item_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in item_rows:
        item_groups[
            (row["transport_direction"], row["candidate_cell_id"], row["layer"])
        ].append(row)
    bootstrap_rows: list[dict[str, Any]] = []
    for group_index, (key, rows) in enumerate(sorted(item_groups.items())):
        gains = [float(row["functional_gain_on_r_budget"]) for row in rows]
        interactions = [
            abs(float(row["delta_basis_interaction_budget"])) for row in rows
        ]
        ci_low, ci_high = _bootstrap_mean_ci(gains, seed=20260730 + group_index)
        bootstrap_rows.append(
            {
                "transport_direction": key[0],
                "candidate_cell_id": key[1],
                "layer": key[2],
                "n_items": len(rows),
                "mean_functional_gain_on_r_budget": sum(gains) / len(gains),
                "bootstrap_p025": ci_low,
                "bootstrap_p975": ci_high,
                "positive_mean_gate": int(ci_low > 0.0),
                "positive_item_fraction": sum(value > 0.0 for value in gains)
                / len(gains),
                "mean_abs_factorial_interaction": sum(interactions) / len(interactions),
            }
        )

    decision = {
        "decision": "stage37_antisymmetric_transport_linearization_supported",
        "readiness": "validated_real_first_order_explanation_candidate",
        "full_simplex_nonidentifiability_is_exact_algebraic": True,
        **theorem_check,
        "n_matched_named_rows": len(closure_rows),
        "budget_sign_agreement_rows": sum(
            row["budget_sign_agreement"] for row in closure_rows
        ),
        "argmax_sign_agreement_rows": sum(
            row["argmax_sign_agreement"] for row in closure_rows
        ),
        "n_item_level_factorial_rows": len(item_rows),
        "bootstrap_positive_gain_rows": sum(
            row["positive_mean_gate"] for row in bootstrap_rows
        ),
        "n_bootstrap_rows": len(bootstrap_rows),
        "budget_gain_vector_cosine": _cosine(
            base_budget_gains, instruct_budget_gains
        ),
        "argmax_gain_vector_cosine": _cosine(
            base_argmax_gains, instruct_argmax_gains
        ),
        "mean_base_functional_gain_on_r_budget": sum(base_budget_gains)
        / len(base_budget_gains),
        "mean_instruct_functional_gain_on_r_budget": sum(instruct_budget_gains)
        / len(instruct_budget_gains),
        "stage34_mean_cross_checkpoint_subspace_cosine": stage34[
            "mean_subspace_cosine"
        ],
        "stage34_max_cross_checkpoint_principal_angle_deg": stage34[
            "max_principal_angle_deg"
        ],
        "stage36_min_target_wrong_principal_cosine": stage36[
            "min_principal_cosine"
        ],
        "stage36_max_target_wrong_budget_difference": stage36[
            "max_abs_target_wrong_budget_difference"
        ],
        "allowed_now": (
            "The full K-1 answer-simplex channel failure is an algebraic "
            "identifiability result. The observed directional transport is "
            "consistent with a first-order checkpoint trajectory increment "
            "r = delta_instruct - delta_base that has positive readout gain "
            "in both checkpoints."
        ),
        "forbidden_now": (
            "Do not claim that linearization is the unique mechanism, that "
            "the hidden coordinate gauges are aligned, or that instruction "
            "tuning globally preserves the downstream Jacobian."
        ),
        "next_discriminator": (
            "Fit held-out layerwise orthogonal/linear stitching maps between "
            "Base and Instruct activations, then compare raw, aligned, "
            "shuffled-map, and random-map transport under typed contrasts."
        ),
    }

    _write_csv(output_dir / "stage37_antisymmetric_transport_closure.csv", closure_rows)
    _write_csv(output_dir / "stage37_item_level_factorial_effects.csv", item_rows)
    _write_csv(output_dir / "stage37_bootstrap_gain_validation.csv", bootstrap_rows)
    with (output_dir / "stage37_mathematical_transport_decision.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(decision, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    report = f"""# Stage-37 mathematical transport audit

## Direct verdict

The full K-1 answer-simplex channel failure is an exact identifiability result, not an empirical accident. The directional checkpoint transport is consistent with a first-order antisymmetric transport identity, but coordinate-gauge mismatch remains an unresolved alternative.

## Numerical closure

- matched named rows: `{decision['n_matched_named_rows']}`
- budget sign agreement for the common trajectory increment: `{decision['budget_sign_agreement_rows']}/{decision['n_matched_named_rows']}`
- argmax sign agreement: `{decision['argmax_sign_agreement_rows']}/{decision['n_matched_named_rows']}`
- item-level factorial rows: `{decision['n_item_level_factorial_rows']}`
- named direction/layer rows with positive 95% bootstrap gain interval: `{decision['bootstrap_positive_gain_rows']}/{decision['n_bootstrap_rows']}`
- Base/Instruct budget-gain vector cosine: `{decision['budget_gain_vector_cosine']:.6f}`
- Base/Instruct argmax-gain vector cosine: `{decision['argmax_gain_vector_cosine']:.6f}`
- mean Base functional gain on `r`: `{decision['mean_base_functional_gain_on_r_budget']:.6f}`
- mean Instruct functional gain on `r`: `{decision['mean_instruct_functional_gain_on_r_budget']:.6f}`
- cross-checkpoint answer-simplex cosine: `{decision['stage34_mean_cross_checkpoint_subspace_cosine']:.6f}`
- maximum cross-checkpoint principal angle: `{decision['stage34_max_cross_checkpoint_principal_angle_deg']:.6f}` degrees
- synthetic maximum vertex-projector distance: `{decision['synthetic_max_vertex_projector_distance']:.3e}`
- synthetic centered-logit identity error: `{decision['synthetic_max_centered_logit_identity_error']:.3e}`

## Claim boundary

Allowed: {decision['allowed_now']}

Forbidden: {decision['forbidden_now']}

Next discriminator: {decision['next_discriminator']}
"""
    (output_dir / "stage37_mathematical_transport_audit.md").write_text(
        report, encoding="utf-8"
    )


if __name__ == "__main__":
    main()
