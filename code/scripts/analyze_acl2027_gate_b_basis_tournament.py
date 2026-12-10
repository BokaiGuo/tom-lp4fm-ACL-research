#!/usr/bin/env python3
"""Validate and analyze the ACL 2027 matched four-basis Gate-B tournament.

This is deliberately a CPU-only, post-hoc analyzer.  It does not score a
model, extract activations, discover components, fit an SAE/transcoder, or
modify model parameters.  It consumes already materialized basis manifests,
stability records, and paired validation-world intervention effects.

The shipped contract is an unregistered local draft and therefore fails
closed.  Fixture runs exercise every diagnostic but can never pass Gate B.
Scientific promotion additionally requires an exact contract hash, an
external timestamp, a claim-eligible Gate-A decision, real activation
metadata, and explicit scoring/activation/intervention authorization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "acl2027_gate_b_basis_tournament_contract_v1"
RUN_SCHEMA_VERSION = "acl2027_gate_b_basis_tournament_run_v1"
BASES = (
    "native_post_gating_mlp_neurons",
    "neuron_communities",
    "learned_features",
    "residual_subspaces",
)
CONTROL_ARMS = (
    "random_same_layer",
    "high_activation",
    "magnitude_matched",
)
ARMS = ("selected", *CONTROL_ARMS)
OUTCOME_CLASSES = ("correct", "hidden_error")
STABILITY_COMPARISONS = ("bootstrap", "seed", "rewrite")
STABILITY_SPLITS = {
    "bootstrap": "discovery",
    "seed": "discovery",
    "rewrite": "validation",
}
EXPECTED_EXTRACTION_POSITION = "final_query_token_before_any_candidate_continuation"
EXPECTED_INTERVENTION_POSITION = "final_query_token_before_candidate_continuation"


class InputValidationError(ValueError):
    """Raised when a Gate-B integrity or leakage invariant is violated."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"Could not load JSON object {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise InputValidationError(f"Expected JSON object: {path}")
    return payload


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def _finite(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"{label} must be numeric") from exc
    if not math.isfinite(number):
        raise InputValidationError(f"{label} must be finite")
    return number


def _resolve(root: Path, raw: Any) -> Path:
    path = Path(str(raw))
    return path if path.is_absolute() else root / path


def _validate_file_hash(
    root: Path,
    record: Mapping[str, Any],
    path_field: str,
    hash_field: str,
) -> Path:
    if path_field not in record or hash_field not in record:
        raise InputValidationError(f"Missing artifact reference {path_field}/{hash_field}")
    expected = str(record[hash_field])
    if not _is_sha256(expected):
        raise InputValidationError(f"{hash_field} must be a lowercase SHA-256")
    path = _resolve(root, record[path_field])
    if not path.is_file():
        raise InputValidationError(f"Artifact does not exist: {path}")
    observed = sha256(path)
    if observed != expected:
        raise InputValidationError(
            f"Hash mismatch for {path_field}: expected {expected}, observed {observed}"
        )
    return path


def validate_contract(contract: Mapping[str, Any]) -> None:
    if contract.get("schema_version") != SCHEMA_VERSION:
        raise InputValidationError("Unexpected Gate-B contract schema_version")
    if tuple(contract.get("bases", [])) != BASES:
        raise InputValidationError("Contract must name exactly the frozen four bases")
    if tuple(contract.get("matched_controls", [])) != CONTROL_ARMS:
        raise InputValidationError("Contract must name exactly the three matched controls")
    if tuple(contract.get("outcome_classes", [])) != OUTCOME_CLASSES:
        raise InputValidationError("Contract must keep correct and hidden_error separate")
    if tuple(contract.get("stability_comparisons", [])) != STABILITY_COMPARISONS:
        raise InputValidationError("Contract stability comparisons changed")
    scope = contract.get("scope", {})
    prohibited = (
        "target_model_parameter_updates_allowed",
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_or_adapter_training_allowed",
        "weight_editing_allowed",
        "target_model_optimizer_steps_allowed",
        "executor_runs_model",
        "executor_fits_basis",
    )
    if any(scope.get(field) is not False for field in prohibited):
        raise InputValidationError("Contract must prohibit training and model execution")
    analysis = contract.get("analysis", {})
    if analysis.get("pooled_fidelity_prohibited") is not True:
        raise InputValidationError("Contract must prohibit pooled correct/error fidelity")
    split = contract.get("split_contract", {})
    if split.get("locked_test_may_enter_gate_b_effect_rows") is not False:
        raise InputValidationError("Gate-B contract may not consume locked-test effect rows")
    authorization = contract.get("authorization", {})
    if authorization.get("external_timestamp_required") is not True:
        raise InputValidationError("Gate-B contract must require an external timestamp")
    if authorization.get("gate_a_pass_required") is not True:
        raise InputValidationError("Gate-B contract must require a Gate-A pass")
    for key in (
        "world_cluster_bootstrap_resamples",
        "minimum_validation_worlds_per_basis_outcome",
        "minimum_seeds",
        "minimum_rewrite_families",
        "minimum_stability_pairs_per_basis_outcome_comparison",
    ):
        if int(analysis.get(key, 0)) < 1:
            raise InputValidationError(f"analysis.{key} must be positive")
    for key in (
        "selection_similarity_min",
        "functional_effect_correlation_min",
        "effect_sign_agreement_min",
        "seed_sign_consistency_min",
        "rewrite_sign_consistency_min",
    ):
        value = _finite(analysis.get(key), f"analysis.{key}")
        if not -1.0 <= value <= 1.0:
            raise InputValidationError(f"analysis.{key} must be within [-1, 1]")


def matched_budget_signature(manifest: Mapping[str, Any]) -> str:
    payload = {
        "layer_scope": [str(value) for value in manifest["layer_scope"]],
        "causal_budget_units": int(manifest["causal_budget_units"]),
        "effective_rank_or_scalar_units": int(
            manifest["effective_rank_or_scalar_units"]
        ),
        "discovery_prompt_count": int(manifest["discovery_prompt_count"]),
        "intervention_compute_units": _finite(
            manifest["intervention_compute_units"], "intervention_compute_units"
        ),
        "intervention_position": str(manifest["intervention_position"]),
    }
    return canonical_sha256(payload)


def _validate_activation_metadata(
    contract: Mapping[str, Any],
    manifest: Mapping[str, Any],
    metadata: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    required = set(contract["activation_metadata_required_fields"])
    missing = sorted(required - set(metadata))
    if missing:
        raise InputValidationError(f"{label} activation metadata missing fields: {missing}")
    for field in ("model_id", "model_revision", "tokenizer_sha256", "precision"):
        if str(metadata[field]) != str(manifest[field]):
            raise InputValidationError(f"{label} metadata disagrees on {field}")
    if metadata.get("extraction_position") != EXPECTED_EXTRACTION_POSITION:
        raise InputValidationError(f"{label} activation extraction position is invalid")
    if int(metadata.get("activation_row_count", 0)) < 1:
        raise InputValidationError(f"{label} activation_row_count must be positive")
    if not _is_sha256(metadata.get("prompt_manifest_sha256")):
        raise InputValidationError(f"{label} prompt_manifest_sha256 is invalid")
    if metadata.get("mock_fallback_used") is not False:
        raise InputValidationError(f"{label} activation metadata used a mock fallback")
    if not isinstance(metadata.get("fixture"), bool):
        raise InputValidationError(f"{label} activation fixture flag must be boolean")
    return {
        "data_class": str(metadata["data_class"]),
        "fixture": bool(metadata["fixture"]),
        "activation_row_count": int(metadata["activation_row_count"]),
        "extraction_position": str(metadata["extraction_position"]),
    }


def validate_basis_manifests(
    contract: Mapping[str, Any],
    run: Mapping[str, Any],
    root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    records = run.get("basis_manifests")
    if not isinstance(records, list) or len(records) != len(BASES):
        raise InputValidationError("basis_manifests must contain exactly four records")
    required = set(contract["basis_manifest_required_fields"])
    by_basis: dict[str, dict[str, Any]] = {}
    audit: dict[str, Any] = {}
    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            raise InputValidationError(f"basis_manifests[{index}] must be an object")
        missing = sorted(required - set(raw))
        if missing:
            raise InputValidationError(
                f"basis_manifests[{index}] missing fields: {missing}"
            )
        basis = str(raw["basis_id"])
        if basis not in BASES or basis in by_basis:
            raise InputValidationError(f"Unknown or duplicate basis_id {basis!r}")
        if raw.get("target_model_weights_modified") is not False:
            raise InputValidationError(f"{basis} modified target-model weights")
        if raw.get("mock_fallback_used") is not False:
            raise InputValidationError(f"{basis} used a mock fallback")
        if raw.get("selection_split") != "discovery":
            raise InputValidationError(f"{basis} selection must use discovery only")
        if raw.get("tuning_split") != "validation":
            raise InputValidationError(f"{basis} tuning must use validation only")
        if raw.get("locked_test_used_for_selection_or_tuning") is not False:
            raise InputValidationError(f"{basis} used locked test for selection/tuning")
        if not isinstance(raw.get("fixture"), bool):
            raise InputValidationError(f"{basis} fixture flag must be boolean")
        for field in ("tokenizer_sha256", "selection_freeze_sha256"):
            if not _is_sha256(raw[field]):
                raise InputValidationError(f"{basis}.{field} is not a SHA-256")
        layers = raw.get("layer_scope")
        if (
            not isinstance(layers, list)
            or not layers
            or any(not str(layer) for layer in layers)
            or len({str(layer) for layer in layers}) != len(layers)
        ):
            raise InputValidationError(f"{basis}.layer_scope must be a unique list")
        for field in (
            "causal_budget_units",
            "effective_rank_or_scalar_units",
            "discovery_prompt_count",
        ):
            if int(raw[field]) < 1:
                raise InputValidationError(f"{basis}.{field} must be positive")
        if int(raw["causal_budget_units"]) != int(
            raw["effective_rank_or_scalar_units"]
        ):
            raise InputValidationError(
                f"{basis} causal units and scalar/rank-equivalent budget differ"
            )
        if _finite(raw["intervention_compute_units"], field) <= 0:
            raise InputValidationError(f"{basis}.intervention_compute_units must be positive")
        if raw.get("intervention_position") != EXPECTED_INTERVENTION_POSITION:
            raise InputValidationError(f"{basis} intervention position is invalid")
        if int(raw["alternative_equivalent_selection_count"]) < 0:
            raise InputValidationError(
                f"{basis}.alternative_equivalent_selection_count must be nonnegative"
            )

        basis_path = _validate_file_hash(
            root, raw, "basis_artifact_path", "basis_artifact_sha256"
        )
        activation_path = _validate_file_hash(
            root, raw, "activation_artifact_path", "activation_artifact_sha256"
        )
        metadata_path = _validate_file_hash(
            root, raw, "activation_metadata_path", "activation_metadata_sha256"
        )
        metadata = load_json(metadata_path)
        metadata_audit = _validate_activation_metadata(
            contract, raw, metadata, f"basis {basis}"
        )
        signature = matched_budget_signature(raw)
        record = dict(raw)
        record["budget_signature_sha256"] = signature
        record["activation_metadata"] = metadata
        by_basis[basis] = record
        audit[basis] = {
            "basis_artifact": {
                "path": str(basis_path),
                "sha256": str(raw["basis_artifact_sha256"]),
            },
            "activation_artifact": {
                "path": str(activation_path),
                "sha256": str(raw["activation_artifact_sha256"]),
            },
            "activation_metadata": {
                "path": str(metadata_path),
                "sha256": str(raw["activation_metadata_sha256"]),
                **metadata_audit,
            },
            "selection_freeze_sha256": str(raw["selection_freeze_sha256"]),
            "budget_signature_sha256": signature,
            "alternative_equivalent_selection_count": int(
                raw["alternative_equivalent_selection_count"]
            ),
        }

    if set(by_basis) != set(BASES):
        raise InputValidationError("All four frozen bases are required")
    matched_fields = contract["matched_budget_fields"]
    reference = by_basis[BASES[0]]
    mismatches: dict[str, dict[str, Any]] = {}
    for basis in BASES[1:]:
        candidate = by_basis[basis]
        for field in matched_fields:
            left = reference[field]
            right = candidate[field]
            if field == "layer_scope":
                left = [str(value) for value in left]
                right = [str(value) for value in right]
            if left != right:
                mismatches.setdefault(basis, {})[field] = {
                    "reference": left,
                    "observed": right,
                }
    if mismatches:
        raise InputValidationError(f"Matched basis budget violation: {mismatches}")
    model_fields = ("model_id", "model_revision", "tokenizer_sha256", "precision")
    for basis in BASES[1:]:
        for field in model_fields:
            if by_basis[basis][field] != reference[field]:
                raise InputValidationError(
                    f"Basis tournament changes {field} between {BASES[0]} and {basis}"
                )
    signatures = {record["budget_signature_sha256"] for record in by_basis.values()}
    if len(signatures) != 1:
        raise InputValidationError("Matched basis budget signatures differ")
    return by_basis, {
        "status": "PASS",
        "common_budget_signature_sha256": next(iter(signatures)),
        "matched_fields": {
            field: reference[field] for field in matched_fields
        },
        "basis_artifacts": audit,
    }


def validate_stability_records(
    contract: Mapping[str, Any], rows: Any
) -> dict[str, dict[str, dict[str, list[dict[str, Any]]]]]:
    if not isinstance(rows, list) or not rows:
        raise InputValidationError("stability_records must be a non-empty list")
    required = set(contract["stability_record_required_fields"])
    grouped: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        basis: {
            outcome: {comparison: [] for comparison in STABILITY_COMPARISONS}
            for outcome in OUTCOME_CLASSES
        }
        for basis in BASES
    }
    seen: set[tuple[str, str, str, str]] = set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise InputValidationError(f"stability_records[{index}] must be an object")
        missing = sorted(required - set(raw))
        if missing:
            raise InputValidationError(f"stability_records[{index}] missing {missing}")
        basis = str(raw["basis_id"])
        comparison = str(raw["comparison_type"])
        outcome = str(raw["outcome_class"])
        if basis not in BASES or comparison not in STABILITY_COMPARISONS:
            raise InputValidationError(f"Unknown stability basis/comparison at row {index}")
        if outcome not in OUTCOME_CLASSES:
            raise InputValidationError(f"Unknown outcome_class at stability row {index}")
        if raw.get("split_used") != STABILITY_SPLITS[comparison]:
            raise InputValidationError(
                f"{comparison} stability must use {STABILITY_SPLITS[comparison]}"
            )
        pair_id = str(raw["pair_id"])
        if not pair_id:
            raise InputValidationError("stability pair_id must be non-empty")
        key = (basis, comparison, outcome, pair_id)
        if key in seen:
            raise InputValidationError(f"Duplicate stability pair {key}")
        seen.add(key)
        similarity = _finite(raw["component_similarity"], "component_similarity")
        correlation = _finite(
            raw["functional_effect_correlation"], "functional_effect_correlation"
        )
        sign = _finite(raw["effect_sign_agreement"], "effect_sign_agreement")
        if not 0.0 <= similarity <= 1.0:
            raise InputValidationError("component_similarity must be within [0, 1]")
        if not -1.0 <= correlation <= 1.0:
            raise InputValidationError(
                "functional_effect_correlation must be within [-1, 1]"
            )
        if not 0.0 <= sign <= 1.0:
            raise InputValidationError("effect_sign_agreement must be within [0, 1]")
        if not _is_sha256(raw["source_artifact_sha256"]):
            raise InputValidationError("source_artifact_sha256 is invalid")
        normalized = dict(raw)
        normalized["component_similarity"] = similarity
        normalized["functional_effect_correlation"] = correlation
        normalized["effect_sign_agreement"] = sign
        grouped[basis][outcome][comparison].append(normalized)
    return grouped


def validate_effect_rows(
    contract: Mapping[str, Any],
    rows: Any,
    basis_manifests: Mapping[str, Mapping[str, Any]],
    common_budget_signature: str,
) -> dict[
    str,
    dict[str, dict[tuple[str, str, int], dict[str, dict[str, Any]]]],
]:
    if not isinstance(rows, list) or not rows:
        raise InputValidationError("effect_rows must be a non-empty list")
    required = set(contract["effect_row_required_fields"])
    grouped: dict[
        str,
        dict[str, dict[tuple[str, str, int], dict[str, dict[str, Any]]]],
    ] = {
        basis: {outcome: defaultdict(dict) for outcome in OUTCOME_CLASSES}
        for basis in BASES
    }
    world_invariants: dict[
        tuple[str, str, int], tuple[str, str, str, str, str]
    ] = {}
    key_sets: dict[str, dict[str, set[tuple[str, str, int]]]] = {
        basis: {outcome: set() for outcome in OUTCOME_CLASSES} for basis in BASES
    }
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise InputValidationError(f"effect_rows[{index}] must be an object")
        missing = sorted(required - set(raw))
        if missing:
            raise InputValidationError(f"effect_rows[{index}] missing fields: {missing}")
        basis = str(raw["basis_id"])
        arm = str(raw["comparison_arm"])
        outcome = str(raw["outcome_class"])
        if basis not in BASES or arm not in ARMS or outcome not in OUTCOME_CLASSES:
            raise InputValidationError(f"Unknown basis/arm/outcome at effect row {index}")
        if raw.get("split") != "validation":
            raise InputValidationError(
                "Gate-B effect rows must use validation; locked test remains sealed"
            )
        world = str(raw["world_id"])
        rewrite = str(raw["rewrite_family"])
        seed = int(raw["seed"])
        if not world or not rewrite:
            raise InputValidationError("world_id and rewrite_family must be non-empty")
        key = (world, rewrite, seed)
        if arm in grouped[basis][outcome][key]:
            raise InputValidationError(f"Duplicate effect row for {basis}/{outcome}/{key}/{arm}")
        observed = str(raw["observed_winner"])
        intervened = str(raw["intervention_winner"])
        if not observed or not intervened:
            raise InputValidationError("Winner labels must be non-empty")
        exact = raw["exact_winner_match"]
        if exact not in (0, 1, False, True):
            raise InputValidationError("exact_winner_match must be binary")
        if bool(exact) != (observed == intervened):
            raise InputValidationError("exact_winner_match disagrees with winner labels")
        effect = _finite(raw["effect_value"], "effect_value")
        for field in (
            "selection_freeze_sha256",
            "budget_signature_sha256",
            "prompt_sha256",
            "component_set_sha256",
        ):
            if not _is_sha256(raw[field]):
                raise InputValidationError(f"effect_rows[{index}].{field} is invalid")
        if raw["selection_freeze_sha256"] != basis_manifests[basis]["selection_freeze_sha256"]:
            raise InputValidationError(f"{basis} effect row uses an unfrozen component set")
        if raw["budget_signature_sha256"] != common_budget_signature:
            raise InputValidationError(f"{basis} effect row budget signature does not match")
        row_budget_signature = matched_budget_signature(raw)
        if row_budget_signature != common_budget_signature:
            raise InputValidationError(
                f"{basis}/{arm} effect row has unmatched layer/rank/compute budget"
            )
        for field in contract["matched_budget_fields"]:
            expected_value = basis_manifests[basis][field]
            observed_value = raw[field]
            if field == "layer_scope":
                expected_value = [str(value) for value in expected_value]
                observed_value = [str(value) for value in observed_value]
            if observed_value != expected_value:
                raise InputValidationError(
                    f"{basis}/{arm} effect row changes matched budget field {field}"
                )
        invariant = (
            str(raw["template_family"]),
            str(raw["lexicon_family"]),
            str(raw["prompt_sha256"]),
            observed,
            outcome,
        )
        if key in world_invariants and world_invariants[key] != invariant:
            raise InputValidationError(
                f"Matched tournament changed prompt/world invariants for {key}"
            )
        world_invariants[key] = invariant
        normalized = dict(raw)
        normalized["seed"] = seed
        normalized["exact_winner_match"] = int(bool(exact))
        normalized["effect_value"] = effect
        grouped[basis][outcome][key][arm] = normalized
        key_sets[basis][outcome].add(key)

    reference_sets = key_sets[BASES[0]]
    for basis in BASES:
        for outcome in OUTCOME_CLASSES:
            if not key_sets[basis][outcome]:
                raise InputValidationError(f"Missing effect rows for {basis}/{outcome}")
            if key_sets[basis][outcome] != reference_sets[outcome]:
                raise InputValidationError(
                    f"Four bases do not share matched keys for {outcome}: {basis} differs"
                )
            for key, arms in grouped[basis][outcome].items():
                if set(arms) != set(ARMS):
                    missing = sorted(set(ARMS) - set(arms))
                    raise InputValidationError(
                        f"Incomplete matched controls for {basis}/{outcome}/{key}: {missing}"
                    )
                prompt_hashes = {str(row["prompt_sha256"]) for row in arms.values()}
                observed_winners = {str(row["observed_winner"]) for row in arms.values()}
                if len(prompt_hashes) != 1 or len(observed_winners) != 1:
                    raise InputValidationError(
                        f"Control arm changed prompt or observed winner for {basis}/{outcome}/{key}"
                    )
                component_hashes = {str(row["component_set_sha256"]) for row in arms.values()}
                if len(component_hashes) != len(ARMS):
                    raise InputValidationError(
                        f"Control component sets collide for {basis}/{outcome}/{key}"
                    )
    return grouped


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise InputValidationError("Cannot summarize an empty metric")
    return float(sum(values) / len(values))


def _quantile_interval(
    world_values: Sequence[float], seed: int, resamples: int, confidence: float
) -> list[float]:
    values = np.asarray(world_values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise InputValidationError("World-cluster bootstrap needs at least two finite worlds")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    alpha = 1.0 - confidence
    return [
        float(value)
        for value in np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    ]


def _sign(value: float, tolerance: float = 1e-12) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _stability_summary(
    records: Sequence[Mapping[str, Any]], analysis: Mapping[str, Any]
) -> dict[str, Any]:
    minimum = int(analysis["minimum_stability_pairs_per_basis_outcome_comparison"])
    similarities = [float(row["component_similarity"]) for row in records]
    correlations = [float(row["functional_effect_correlation"]) for row in records]
    signs = [float(row["effect_sign_agreement"]) for row in records]
    coverage = len(records) >= minimum
    summary = {
        "pair_count": len(records),
        "minimum_pair_count": minimum,
        "component_similarity_mean": _mean(similarities) if similarities else None,
        "component_similarity_min": min(similarities) if similarities else None,
        "functional_effect_correlation_mean": _mean(correlations) if correlations else None,
        "functional_effect_correlation_min": min(correlations) if correlations else None,
        "effect_sign_agreement_mean": _mean(signs) if signs else None,
        "effect_sign_agreement_min": min(signs) if signs else None,
        "coverage_pass": coverage,
    }
    summary["criteria_met"] = bool(
        coverage
        and summary["component_similarity_mean"]
        >= float(analysis["selection_similarity_min"])
        and summary["functional_effect_correlation_mean"]
        >= float(analysis["functional_effect_correlation_min"])
        and summary["effect_sign_agreement_mean"]
        >= float(analysis["effect_sign_agreement_min"])
    )
    return summary


def _group_mean(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    return _mean(float(row[field]) for row in rows)


def _functional_summary(
    cells: Mapping[tuple[str, str, int], Mapping[str, Mapping[str, Any]]],
    outcome: str,
    analysis: Mapping[str, Any],
    seed_offset: int,
) -> dict[str, Any]:
    selected_rows = [arms["selected"] for _, arms in sorted(cells.items())]
    worlds = sorted({str(row["world_id"]) for row in selected_rows})
    seeds = sorted({int(row["seed"]) for row in selected_rows})
    rewrites = sorted({str(row["rewrite_family"]) for row in selected_rows})
    minimum_worlds = int(analysis["minimum_validation_worlds_per_basis_outcome"])
    minimum_seeds = int(analysis["minimum_seeds"])
    minimum_rewrites = int(analysis["minimum_rewrite_families"])
    selected_overall = _group_mean(selected_rows, "effect_value")
    selected_sign = _sign(selected_overall)
    seed_means = {
        str(seed): _group_mean(
            [row for row in selected_rows if int(row["seed"]) == seed],
            "effect_value",
        )
        for seed in seeds
    }
    rewrite_means = {
        rewrite: _group_mean(
            [row for row in selected_rows if str(row["rewrite_family"]) == rewrite],
            "effect_value",
        )
        for rewrite in rewrites
    }
    seed_consistency = _mean(
        float(_sign(value) == selected_sign) for value in seed_means.values()
    )
    rewrite_consistency = _mean(
        float(_sign(value) == selected_sign) for value in rewrite_means.values()
    )

    def fidelity(arm: str) -> dict[str, Any]:
        by_world: dict[str, list[float]] = defaultdict(list)
        for cell_arms in cells.values():
            row = cell_arms[arm]
            by_world[str(row["world_id"])].append(float(row["exact_winner_match"]))
        values = [_mean(by_world[world]) for world in sorted(by_world)]
        return {
            "outcome_class": outcome,
            "arm": arm,
            "independent_unit": "world",
            "n_worlds": len(values),
            "exact_winner_fidelity": _mean(values),
        }

    controls: dict[str, Any] = {}
    resamples = int(analysis["world_cluster_bootstrap_resamples"])
    confidence = float(analysis["confidence_level"])
    bootstrap_seed = int(analysis["world_cluster_bootstrap_seed"]) + seed_offset
    for control_index, control in enumerate(CONTROL_ARMS):
        world_deltas: dict[str, list[float]] = defaultdict(list)
        for cell_arms in cells.values():
            selected = cell_arms["selected"]
            control_row = cell_arms[control]
            if selected["world_id"] != control_row["world_id"]:
                raise InputValidationError("Selected/control world mismatch")
            world_deltas[str(selected["world_id"])].append(
                float(selected["effect_value"]) - float(control_row["effect_value"])
            )
        values = [_mean(world_deltas[world]) for world in sorted(world_deltas)]
        interval = _quantile_interval(
            values,
            bootstrap_seed + control_index,
            resamples,
            confidence,
        )
        controls[control] = {
            "independent_unit": "world",
            "n_worlds": len(values),
            "selected_minus_control_effect": _mean(values),
            "world_cluster_bootstrap_interval": interval,
            "lcb_threshold": float(analysis["matched_control_effect_lift_lcb_min"]),
            "criteria_met": bool(
                interval[0] > float(analysis["matched_control_effect_lift_lcb_min"])
            ),
            "control_exact_winner_fidelity": fidelity(control)[
                "exact_winner_fidelity"
            ],
        }

    coverage_pass = bool(
        len(worlds) >= minimum_worlds
        and len(seeds) >= minimum_seeds
        and len(rewrites) >= minimum_rewrites
    )
    functional_pass = bool(
        coverage_pass
        and seed_consistency >= float(analysis["seed_sign_consistency_min"])
        and rewrite_consistency >= float(analysis["rewrite_sign_consistency_min"])
        and all(item["criteria_met"] for item in controls.values())
    )
    return {
        "outcome_class": outcome,
        "coverage": {
            "n_worlds": len(worlds),
            "minimum_worlds": minimum_worlds,
            "n_seeds": len(seeds),
            "minimum_seeds": minimum_seeds,
            "n_rewrite_families": len(rewrites),
            "minimum_rewrite_families": minimum_rewrites,
            "criteria_met": coverage_pass,
        },
        "selected_effect": selected_overall,
        "seed_effect_means": seed_means,
        "seed_sign_consistency": seed_consistency,
        "rewrite_effect_means": rewrite_means,
        "rewrite_sign_consistency": rewrite_consistency,
        "selected_exact_winner_fidelity": fidelity("selected"),
        "matched_control_comparisons": controls,
        "functional_stability_criteria_met": functional_pass,
    }


def _validate_top_level_inputs(
    contract: Mapping[str, Any], run: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    if run.get("schema_version") != RUN_SCHEMA_VERSION:
        raise InputValidationError("Unexpected Gate-B run schema_version")
    design_path = _validate_file_hash(
        root, run, "design_contract_path", "design_contract_sha256"
    )
    split_path = _validate_file_hash(
        root, run, "split_manifest_path", "split_manifest_sha256"
    )
    protocol = contract.get("active_protocol", {})
    protocol_path = _validate_file_hash(
        root, protocol, "path", "sha256"
    )
    split_payload = load_json(split_path)
    if split_payload.get("test_labels_sealed") is not True:
        raise InputValidationError("split manifest must keep locked-test labels sealed")
    disjoint = set(split_payload.get("disjoint_axes", []))
    required = set(contract["split_contract"]["required_disjoint_axes"])
    if not required.issubset(disjoint):
        raise InputValidationError("split manifest lacks required disjointness axes")
    if run.get("locked_test_labels_opened") is not False:
        raise InputValidationError("Gate B may not open locked-test labels")
    if run.get("locked_test_rows_used") not in (0, False):
        raise InputValidationError("Gate B may not consume locked-test rows")
    return {
        "active_protocol": {"path": str(protocol_path), "sha256": protocol["sha256"]},
        "design_contract": {
            "path": str(design_path),
            "sha256": str(run["design_contract_sha256"]),
        },
        "split_manifest": {
            "path": str(split_path),
            "sha256": str(run["split_manifest_sha256"]),
            "test_labels_sealed": True,
            "disjoint_axes": sorted(disjoint),
        },
        "locked_test_labels_opened": False,
        "locked_test_rows_used": 0,
    }


def _gate_a_reference_audit(
    run: Mapping[str, Any], root: Path
) -> tuple[dict[str, Any], list[str]]:
    reasons: list[str] = []
    gate_a = run.get("gate_a_decision")
    if not isinstance(gate_a, dict):
        return {"present": False}, ["gate_a_decision_missing"]
    try:
        path = _validate_file_hash(root, gate_a, "path", "sha256")
        payload = load_json(path)
    except InputValidationError as exc:
        return {"present": True, "integrity_error": str(exc)}, [
            "gate_a_decision_integrity_failure"
        ]
    passed = bool(
        payload.get("claim_eligible") is True
        and payload.get("verdict", {}).get("scientific_gate_pass") is True
    )
    if not passed:
        reasons.append("gate_a_not_claim_eligible_pass")
    return {
        "present": True,
        "path": str(path),
        "sha256": str(gate_a["sha256"]),
        "claim_eligible_gate_a_pass": passed,
    }, reasons


def authorization_audit(
    contract: Mapping[str, Any],
    run: Mapping[str, Any],
    basis_manifests: Mapping[str, Mapping[str, Any]],
    root: Path,
    contract_hash_verified: bool,
) -> dict[str, Any]:
    reasons: list[str] = []
    contract_auth = contract.get("authorization", {})
    run_auth = run.get("authorization", {})
    if not contract_hash_verified:
        reasons.append("contract_hash_not_verified")
    if contract.get("status") != "externally_timestamped_and_authorized":
        reasons.append("contract_not_externally_timestamped_authorized")
    if contract.get("claim_eligible") is not True:
        reasons.append("contract_claim_eligible_not_true")
    for field in (
        "scoring_authorized",
        "activation_extraction_authorized",
        "intervention_authorized",
    ):
        if contract_auth.get(field) is not True:
            reasons.append(f"contract_{field}_not_true")
        if run_auth.get(field) is not True:
            reasons.append(f"run_{field}_not_true")
    contract_timestamp = contract_auth.get("external_timestamp")
    if (
        not isinstance(contract_timestamp, dict)
        or not contract_timestamp.get("uri")
        or not contract_timestamp.get("timestamp_utc")
    ):
        reasons.append("contract_external_timestamp_missing")
    timestamp = run_auth.get("external_timestamp")
    if not isinstance(timestamp, dict) or not timestamp.get("uri") or not timestamp.get(
        "timestamp_utc"
    ):
        reasons.append("external_timestamp_missing")
    elif timestamp != contract_timestamp:
        reasons.append("run_external_timestamp_does_not_match_contract")
    if run.get("fixture") is not False:
        reasons.append("run_fixture_not_explicitly_false")
    if run.get("evidence_class") != "real_fixed_checkpoint_gate_b_tournament":
        reasons.append("run_evidence_class_not_real_gate_b_tournament")
    if run.get("mock_fallback_used") is not False:
        reasons.append("run_mock_fallback_not_explicitly_false")
    if run.get("selection_frozen_before_analysis") is not True:
        reasons.append("selection_not_frozen_before_analysis")
    for basis, manifest in basis_manifests.items():
        metadata = manifest["activation_metadata"]
        if manifest.get("fixture") is not False:
            reasons.append(f"{basis}_manifest_fixture_not_false")
        if manifest.get("data_class") != "real_fixed_checkpoint_basis_artifact":
            reasons.append(f"{basis}_basis_data_class_not_real")
        if metadata.get("fixture") is not False:
            reasons.append(f"{basis}_activation_fixture_not_false")
        if metadata.get("data_class") != "real_fixed_checkpoint_activation":
            reasons.append(f"{basis}_activation_data_class_not_real")
    gate_a_audit, gate_a_reasons = _gate_a_reference_audit(run, root)
    reasons.extend(gate_a_reasons)
    return {
        "authorized": not reasons,
        "reasons": sorted(set(reasons)),
        "contract_hash_verified": contract_hash_verified,
        "external_timestamp": timestamp,
        "gate_a_decision": gate_a_audit,
        "target_model_updates_performed": False,
    }


def analyze_gate_b(
    contract: Mapping[str, Any],
    run: Mapping[str, Any],
    *,
    artifact_root: Path = Path.cwd(),
    contract_hash_verified: bool = False,
) -> dict[str, Any]:
    """Analyze a matched basis tournament without executing a model."""

    validate_contract(contract)
    input_audit = _validate_top_level_inputs(contract, run, artifact_root)
    basis_manifests, budget_audit = validate_basis_manifests(
        contract, run, artifact_root
    )
    stability = validate_stability_records(contract, run.get("stability_records"))
    effects = validate_effect_rows(
        contract,
        run.get("effect_rows"),
        basis_manifests,
        str(budget_audit["common_budget_signature_sha256"]),
    )
    authorization = authorization_audit(
        contract,
        run,
        basis_manifests,
        artifact_root,
        contract_hash_verified,
    )
    analysis = contract["analysis"]
    basis_results: dict[str, Any] = {}
    diagnostic_stable: list[str] = []
    for basis_index, basis in enumerate(BASES):
        stability_summary: dict[str, Any] = {}
        functional_summary: dict[str, Any] = {}
        stability_pass = True
        functional_pass = True
        for outcome_index, outcome in enumerate(OUTCOME_CLASSES):
            stability_summary[outcome] = {}
            for comparison in STABILITY_COMPARISONS:
                summary = _stability_summary(
                    stability[basis][outcome][comparison], analysis
                )
                stability_summary[outcome][comparison] = summary
                stability_pass = stability_pass and bool(summary["criteria_met"])
            functional = _functional_summary(
                effects[basis][outcome],
                outcome,
                analysis,
                basis_index * 100 + outcome_index * 10,
            )
            functional_summary[outcome] = functional
            functional_pass = functional_pass and bool(
                functional["functional_stability_criteria_met"]
            )
        diagnostic = bool(stability_pass and functional_pass)
        if diagnostic:
            diagnostic_stable.append(basis)
        alternative_count = int(
            basis_manifests[basis]["alternative_equivalent_selection_count"]
        )
        basis_results[basis] = {
            "stability": stability_summary,
            "functional_effects": functional_summary,
            "separate_fidelity": {
                outcome: functional_summary[outcome][
                    "selected_exact_winner_fidelity"
                ]
                for outcome in OUTCOME_CLASSES
            },
            "diagnostic_stability_criteria_met": diagnostic,
            "detection_conclusion": (
                "stable_basis_candidate_for_future_gate_c"
                if diagnostic
                else "basis_did_not_meet_gate_b_diagnostic_criteria"
            ),
            "unique_localization": {
                "supported": False,
                "alternative_equivalent_selection_count": alternative_count,
                "reason": "Gate B tests stable detection, not unique localization; equivalent selections are reported separately.",
            },
        }

    scientific_pass = bool(authorization["authorized"] and diagnostic_stable)
    if not authorization["authorized"]:
        status = "fail_closed_unauthorized_or_fixture"
    elif not diagnostic_stable:
        status = "authorized_no_stable_basis"
    else:
        status = "pass"
    return {
        "schema_version": "acl2027_gate_b_basis_tournament_verdict_v1",
        "artifact_type": "acl2027_gate_b_basis_tournament_verdict",
        "evidence_class": (
            "claim_eligible_gate_b_analysis"
            if scientific_pass
            else "design_or_fixture_diagnostic"
        ),
        "claim_eligible": scientific_pass,
        "status": status,
        "scientific_gate_b_pass": scientific_pass,
        "authorization": authorization,
        "input_audit": input_audit,
        "matched_budget_audit": budget_audit,
        "independent_unit": "world",
        "locked_test_access": {
            "labels_opened": False,
            "rows_used": 0,
            "selection_or_tuning_use": False,
        },
        "basis_results": basis_results,
        "separate_fidelity": {
            basis: basis_results[basis]["separate_fidelity"] for basis in BASES
        },
        "diagnostic_stable_bases": diagnostic_stable,
        "scientifically_licensed_stable_bases": (
            diagnostic_stable if scientific_pass else []
        ),
        "basis_winner": None,
        "target_model_training_or_parameter_update_performed": False,
        "claim_boundary": (
            "A stable diagnostic basis is not a unique localization result. "
            "Fixture success, code presence, or an unregistered local contract "
            "cannot pass Gate B. Correct and hidden-error fidelity remain separate."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--artifact-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    contract = load_json(args.contract)
    run = load_json(args.run)
    expected_contract_hash = str(run.get("contract_sha256", ""))
    contract_hash_verified = bool(
        _is_sha256(expected_contract_hash)
        and expected_contract_hash == sha256(args.contract)
    )
    print(
        "Validating matched four-basis budgets and estimating world-cluster "
        "stability separately for correct and hidden-error decisions."
    )
    verdict = analyze_gate_b(
        contract,
        run,
        artifact_root=args.artifact_root.resolve(),
        contract_hash_verified=contract_hash_verified,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": verdict["status"],
                "scientific_gate_b_pass": verdict["scientific_gate_b_pass"],
                "diagnostic_stable_bases": verdict["diagnostic_stable_bases"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
