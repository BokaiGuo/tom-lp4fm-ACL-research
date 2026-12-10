#!/usr/bin/env python3
"""Analyze ACL 2027 Gate D/G6 structural and contextual linkage.

The analyzer is deliberately CPU-only and post hoc.  It consumes already
materialized behavior (H/W/V), representation metrics, and causal matched-
control metrics for immutable checkpoints.  It never runs a model, extracts
activations, changes weights, or creates substitute evidence.

Fixtures may exercise the software and can receive diagnostic outcomes, but a
scientific Gate-D/G6 pass additionally requires an externally timestamped
contract and run manifest, real fixed-checkpoint provenance, complete immutable
model metadata, and claim-eligible upstream gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CONTRACT_SCHEMA = "acl2027_gate_d_g6_structural_context_contract_v1"
RUN_MANIFEST_SCHEMA = "acl2027_gate_d_g6_run_manifest_v1"
TARGETS = ("H", "W", "V")
SPLITS = ("discovery", "validation", "locked_test")
TRANSFER_AXES = ("lexicon_family", "template_family", "representation_family")
CONTEXT_ARMS = ("baseline", "regrouped")
CAUSAL_ARMS = (
    "selected",
    "random_same_layer",
    "high_activation",
    "magnitude_matched",
)
MATCHED_CONTROLS = CAUSAL_ARMS[1:]
UPSTREAM_GATES = ("G0", "A", "B", "C")


class GateDG6InputError(ValueError):
    """Raised when an input cannot support even a diagnostic analysis."""


@dataclass(frozen=True)
class FittedTarget:
    target: str
    surface_model: Pipeline
    relation_model: Pipeline
    surface_regularization: float
    relation_regularization: float
    surface_loss: np.ndarray
    relation_loss: np.ndarray
    row_advantage: np.ndarray


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def timestamp_complete(value: Any) -> bool:
    return isinstance(value, dict) and all(
        isinstance(value.get(field), str) and bool(value[field].strip())
        for field in ("kind", "uri", "timestamp_utc")
    )


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GateDG6InputError(f"{path}: expected a JSON object")
    return payload


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".jsonl", ".ndjson"}:
        frame = pd.read_json(path, lines=True)
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("rows")
        if not isinstance(payload, list):
            raise GateDG6InputError(f"{path}: JSON table must be a list or rows object")
        frame = pd.DataFrame(payload)
    else:
        raise GateDG6InputError(f"{path}: unsupported table extension")
    if frame.empty:
        raise GateDG6InputError(f"{path}: table is empty")
    return frame


def resolve_repo_path(repo_root: Path, raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise GateDG6InputError("artifact path must be a non-empty string")
    relative = Path(raw_path)
    if relative.is_absolute():
        raise GateDG6InputError("artifact paths must be repository-relative")
    root = repo_root.resolve()
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise GateDG6InputError("artifact path escapes repository root")
    return resolved


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def validate_contract(contract: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA:
        errors.append("contract_schema_mismatch")
    for section in (
        "authorization",
        "scope",
        "input_contract",
        "table_contract",
        "analysis",
        "thresholds",
        "gate_rules",
        "planned_output",
    ):
        if not isinstance(contract.get(section), dict):
            errors.append(f"contract_section_missing:{section}")
    if errors:
        return sorted(set(errors))

    scope = contract["scope"]
    required_false = (
        "target_model_parameter_updates_allowed",
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_or_adapter_training_allowed",
        "weight_editing_allowed",
        "optimizer_steps_allowed",
        "analyzer_runs_model",
        "analyzer_extracts_activations",
        "analyzer_performs_interventions",
        "developmental_or_pretraining_origin_claim_allowed",
        "geometry_alone_claim_eligible",
        "pooled_universal_effect_allowed",
    )
    for field in required_false:
        if scope.get(field) is not False:
            errors.append(f"scope_must_be_false:{field}")
    if scope.get("fixed_checkpoint_only") is not True:
        errors.append("scope_fixed_checkpoint_only_required")

    if contract.get("required_upstream_gates") != list(UPSTREAM_GATES):
        errors.append("required_upstream_gates_mismatch")
    table = contract["table_contract"]
    if table.get("splits") != list(SPLITS):
        errors.append("split_contract_mismatch")
    if table.get("transfer_axes") != list(TRANSFER_AXES):
        errors.append("transfer_axes_mismatch")
    if table.get("context_arms") != list(CONTEXT_ARMS):
        errors.append("context_arms_mismatch")
    if table.get("causal_arms") != list(CAUSAL_ARMS):
        errors.append("causal_arms_mismatch")
    if contract["analysis"].get("primary_targets") != list(TARGETS):
        errors.append("primary_targets_mismatch")
    if contract["analysis"].get("per_model_only") is not True:
        errors.append("per_model_analysis_required")
    if contract["analysis"].get("pooled_effect_estimation_prohibited") is not True:
        errors.append("pooled_effect_estimation_must_be_prohibited")
    grid = contract["analysis"].get("regularization_grid")
    if not isinstance(grid, list) or not grid or not all(
        _finite_number(value) and float(value) > 0 for value in grid
    ):
        errors.append("regularization_grid_invalid")
    for field in (
        "world_cluster_bootstrap_resamples",
        "hierarchy_permutation_resamples",
        "minimum_scientific_permutation_resamples",
        "minimum_rows_per_transfer_slice",
        "minimum_worlds_per_model_split",
    ):
        value = contract["analysis"].get(field)
        if not isinstance(value, int) or value < 1:
            errors.append(f"analysis_positive_integer_required:{field}")
    alpha = contract["thresholds"].get("hierarchy_permutation_alpha")
    if not _finite_number(alpha) or not 0 < float(alpha) < 1:
        errors.append("hierarchy_permutation_alpha_invalid")
    if contract["gate_rules"].get("universal_effect_claim_allowed") is not False:
        errors.append("universal_effect_claim_must_be_false")
    if contract["gate_rules"].get("geometry_alone_may_not_pass_gate_d_or_g6") is not True:
        errors.append("geometry_alone_prohibition_missing")
    return sorted(set(errors))


def _contract_authorized(contract: Mapping[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    authorization = contract.get("authorization", {})
    required_status = authorization.get(
        "required_authorized_status", "externally_timestamped_and_authorized"
    )
    if contract.get("status") != required_status:
        errors.append("contract_status_not_externally_timestamped_and_authorized")
    if authorization.get("scientific_analysis_authorized") is not True:
        errors.append("contract_scientific_analysis_not_authorized")
    if not timestamp_complete(authorization.get("external_timestamp")):
        errors.append("contract_external_timestamp_missing_or_incomplete")
    return not errors, errors


def _manifest_audit(
    manifest: Mapping[str, Any],
    contract: Mapping[str, Any],
    contract_path: Path,
    repo_root: Path,
) -> tuple[list[str], dict[str, Path], dict[str, Any]]:
    errors: list[str] = []
    scientific_errors: list[str] = []
    if manifest.get("schema_version") != RUN_MANIFEST_SCHEMA:
        errors.append("run_manifest_schema_mismatch")
    if manifest.get("contract_sha256") != sha256(contract_path):
        errors.append("run_manifest_contract_hash_mismatch")
    if manifest.get("status") != "externally_timestamped_and_authorized":
        scientific_errors.append("run_manifest_status_not_authorized")
    if manifest.get("scientific_analysis_authorized") is not True:
        scientific_errors.append("run_manifest_scientific_analysis_not_authorized")
    if not timestamp_complete(manifest.get("external_timestamp")):
        scientific_errors.append("run_manifest_external_timestamp_missing_or_incomplete")
    if not isinstance(manifest.get("fixture"), bool):
        errors.append("run_manifest_fixture_flag_missing")
    elif manifest.get("fixture") is True:
        scientific_errors.append("fixture_cannot_be_claim_eligible")

    paths: dict[str, Path] = {}
    inputs = manifest.get("inputs")
    required_roles = contract["input_contract"]["required_input_roles"]
    if not isinstance(inputs, dict) or set(inputs) != set(required_roles):
        errors.append("input_roles_must_match_contract_exactly")
    else:
        for role in required_roles:
            record = inputs.get(role)
            if not isinstance(record, dict):
                errors.append(f"input_record_invalid:{role}")
                continue
            try:
                path = resolve_repo_path(repo_root, record.get("path"))
            except GateDG6InputError as exc:
                errors.append(f"input_path_invalid:{role}:{exc}")
                continue
            paths[role] = path
            expected = record.get("sha256")
            observed = sha256(path) if path.is_file() else None
            if not is_sha256(expected) or expected != observed:
                errors.append(f"input_hash_or_existence_failure:{role}")

    renderer = manifest.get("renderer")
    if not isinstance(renderer, dict):
        errors.append("renderer_metadata_missing")
    else:
        for field in contract["renderer_metadata_required_fields"]:
            value = renderer.get(field)
            if field.endswith("sha256"):
                if not is_sha256(value):
                    errors.append(f"renderer_metadata_invalid:{field}")
            elif field == "final_query_token_verified":
                if value is not True:
                    errors.append("renderer_final_query_token_not_verified")
            elif not isinstance(value, str) or not value:
                errors.append(f"renderer_metadata_invalid:{field}")

    models = manifest.get("models")
    model_ids: list[str] = []
    model_metadata_errors: dict[str, list[str]] = {}
    if not isinstance(models, list) or not models:
        errors.append("model_metadata_panel_missing")
    else:
        for index, model in enumerate(models):
            if not isinstance(model, dict):
                errors.append(f"model_metadata_record_invalid:{index}")
                continue
            model_id = model.get("model_id")
            key = str(model_id) if model_id is not None else f"index-{index}"
            local: list[str] = []
            for field in contract["model_metadata_required_fields"]:
                if field not in model:
                    local.append(f"model_metadata_missing:{field}")
            if isinstance(model_id, str) and model_id:
                model_ids.append(model_id)
            else:
                local.append("model_metadata_invalid:model_id")
            for field in (
                "weights_manifest_sha256",
                "config_sha256",
                "tokenizer_sha256",
                "pre_run_weight_fingerprint",
                "post_run_weight_fingerprint",
            ):
                if not is_sha256(model.get(field)):
                    local.append(f"model_metadata_invalid:{field}")
            for field in ("model_family", "exact_revision", "precision", "data_class"):
                if not isinstance(model.get(field), str) or not model[field]:
                    local.append(f"model_metadata_invalid:{field}")
            if model.get("mock_fallback_used") is not False:
                local.append("model_mock_fallback_used")
            if model.get("target_model_parameters_updated") is not False:
                local.append("target_model_parameters_updated")
            if model.get("parameter_update_count") != 0:
                local.append("model_parameter_update_count_not_zero")
            if model.get("no_grad_or_inference_mode") is not True:
                local.append("model_not_in_inference_mode")
            if model.get("pre_run_weight_fingerprint") != model.get(
                "post_run_weight_fingerprint"
            ):
                local.append("model_weight_fingerprint_changed")
            if manifest.get("fixture") is False:
                if model.get("fixture") is not False:
                    local.append("real_run_model_fixture_not_false")
                if model.get("data_class") != contract["input_contract"]["real_data_class"]:
                    local.append("real_run_model_data_class_mismatch")
            else:
                scientific_errors.append(f"fixture_model_not_claim_eligible:{key}")
            if local:
                model_metadata_errors[key] = sorted(set(local))
                errors.extend(f"{key}:{item}" for item in local)
    if len(model_ids) != len(set(model_ids)):
        errors.append("model_ids_not_unique")

    freezes = manifest.get("analysis_freeze")
    if not isinstance(freezes, dict):
        errors.append("analysis_freeze_missing")
    else:
        for field in (
            "surface_columns_sha256",
            "relation_columns_sha256",
            "context_pairing_sha256",
            "component_selection_freeze_sha256",
        ):
            if not is_sha256(freezes.get(field)):
                errors.append(f"analysis_freeze_hash_invalid:{field}")
        surface_columns = (
            contract["table_contract"]["surface_numeric_columns"]
            + contract["table_contract"]["surface_categorical_columns"]
        )
        relation_columns = (
            contract["table_contract"]["relation_numeric_columns"]
            + contract["table_contract"]["relation_categorical_columns"]
        )
        if freezes.get("surface_columns_sha256") != canonical_sha256(surface_columns):
            errors.append("surface_columns_freeze_hash_mismatch")
        if freezes.get("relation_columns_sha256") != canonical_sha256(relation_columns):
            errors.append("relation_columns_freeze_hash_mismatch")

    upstream = manifest.get("upstream_gates")
    if not isinstance(upstream, dict) or set(upstream) != set(UPSTREAM_GATES):
        scientific_errors.append("upstream_gate_records_incomplete")
    else:
        for gate in UPSTREAM_GATES:
            record = upstream[gate]
            if not isinstance(record, dict):
                scientific_errors.append(f"upstream_gate_record_invalid:{gate}")
                continue
            if record.get("claim_eligible") is not True:
                scientific_errors.append(f"upstream_gate_not_claim_eligible:{gate}")
            if record.get("gate_pass") is not True:
                scientific_errors.append(f"upstream_gate_not_passed:{gate}")
            if not is_sha256(record.get("artifact_sha256")):
                scientific_errors.append(f"upstream_gate_hash_invalid:{gate}")
            raw_path = record.get("path")
            if not isinstance(raw_path, str):
                scientific_errors.append(f"upstream_gate_artifact_path_missing:{gate}")
            else:
                try:
                    path = resolve_repo_path(repo_root, raw_path)
                    if not path.is_file() or sha256(path) != record.get("artifact_sha256"):
                        scientific_errors.append(f"upstream_gate_artifact_hash_mismatch:{gate}")
                except GateDG6InputError:
                    scientific_errors.append(f"upstream_gate_artifact_path_invalid:{gate}")

    audit = {
        "model_ids": sorted(model_ids),
        "model_metadata_errors": model_metadata_errors,
        "scientific_authorization_errors": sorted(set(scientific_errors)),
    }
    return sorted(set(errors)), paths, audit


def _validate_required_columns(
    frame: pd.DataFrame, required: Sequence[str], table_name: str
) -> list[str]:
    return [
        f"{table_name}_missing_column:{column}"
        for column in required
        if column not in frame.columns
    ]


def _validate_tables(
    behavior: pd.DataFrame,
    representation: pd.DataFrame,
    causal: pd.DataFrame,
    contract: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> tuple[list[str], dict[str, list[str]]]:
    errors: list[str] = []
    per_model: dict[str, list[str]] = {}
    table_contract = contract["table_contract"]
    errors.extend(
        _validate_required_columns(
            behavior, table_contract["behavior_required_columns"], "behavior"
        )
    )
    errors.extend(
        _validate_required_columns(
            representation,
            table_contract["representation_required_columns"],
            "representation",
        )
    )
    errors.extend(
        _validate_required_columns(
            causal, table_contract["causal_required_columns"], "causal"
        )
    )
    if errors:
        return sorted(set(errors)), per_model

    for name, frame in (
        ("behavior", behavior),
        ("representation", representation),
    ):
        if frame["stimulus_id"].isna().any() or frame["stimulus_id"].duplicated().any():
            errors.append(f"{name}_stimulus_ids_missing_or_not_unique")
    causal_key = ["stimulus_id", "comparison_arm"]
    if causal[causal_key].isna().any().any() or causal.duplicated(causal_key).any():
        errors.append("causal_stimulus_arm_keys_missing_or_not_unique")

    behavior_ids = set(behavior["stimulus_id"].astype(str))
    representation_ids = set(representation["stimulus_id"].astype(str))
    causal_ids = set(causal["stimulus_id"].astype(str))
    if not (behavior_ids == representation_ids == causal_ids):
        errors.append("behavior_representation_causal_stimulus_sets_do_not_match")

    identity_columns = (
        "pair_id",
        "world_id",
        "split",
        "model_id",
        "context_arm",
        "expected_direction",
    )
    behavior_identity = behavior[["stimulus_id", *identity_columns]].copy()
    representation_identity = representation[["stimulus_id", *identity_columns]].copy()
    aligned_representation = behavior_identity.merge(
        representation_identity,
        on="stimulus_id",
        how="outer",
        suffixes=("_behavior", "_representation"),
        indicator=True,
    )
    for column in identity_columns:
        left = aligned_representation[f"{column}_behavior"].astype(str)
        right = aligned_representation[f"{column}_representation"].astype(str)
        if (left != right).any():
            errors.append(f"representation_behavior_metadata_mismatch:{column}")

    causal_identity_counts = causal.groupby("stimulus_id", sort=False)[
        list(identity_columns)
    ].nunique(dropna=False)
    for column in identity_columns:
        if (causal_identity_counts[column] != 1).any():
            errors.append(f"causal_metadata_varies_within_stimulus:{column}")
    causal_identity = causal[["stimulus_id", *identity_columns]].drop_duplicates(
        "stimulus_id"
    )
    aligned_causal = behavior_identity.merge(
        causal_identity,
        on="stimulus_id",
        how="outer",
        suffixes=("_behavior", "_causal"),
        indicator=True,
    )
    for column in identity_columns:
        left = aligned_causal[f"{column}_behavior"].astype(str)
        right = aligned_causal[f"{column}_causal"].astype(str)
        if (left != right).any():
            errors.append(f"causal_behavior_metadata_mismatch:{column}")

    representation_family_alignment = behavior[
        ["stimulus_id", "representation_family"]
    ].merge(
        representation[["stimulus_id", "representation_family"]],
        on="stimulus_id",
        how="outer",
        suffixes=("_behavior", "_representation"),
    )
    if (
        representation_family_alignment["representation_family_behavior"].astype(str)
        != representation_family_alignment[
            "representation_family_representation"
        ].astype(str)
    ).any():
        errors.append("representation_behavior_metadata_mismatch:representation_family")

    declared_models = {
        str(record.get("model_id"))
        for record in manifest.get("models", [])
        if isinstance(record, dict) and record.get("model_id") is not None
    }
    observed_models = set(behavior["model_id"].astype(str))
    if observed_models != declared_models:
        errors.append("behavior_model_panel_does_not_match_manifest")
    if set(representation["model_id"].astype(str)) != declared_models:
        errors.append("representation_model_panel_does_not_match_manifest")
    if set(causal["model_id"].astype(str)) != declared_models:
        errors.append("causal_model_panel_does_not_match_manifest")

    numeric_behavior = [
        "H",
        "V",
        "expected_direction",
        *table_contract["surface_numeric_columns"],
        *table_contract["relation_numeric_columns"],
    ]
    for column in numeric_behavior:
        converted = pd.to_numeric(behavior[column], errors="coerce")
        if converted.isna().any() or not np.isfinite(converted.to_numpy(dtype=float)).all():
            errors.append(f"behavior_numeric_column_invalid:{column}")
    if not set(pd.to_numeric(behavior["H"], errors="coerce").dropna().unique()).issubset(
        {0, 1}
    ):
        errors.append("behavior_H_must_be_binary")
    if not set(pd.to_numeric(behavior["expected_direction"], errors="coerce").dropna().unique()).issubset(
        {-1, 1}
    ):
        errors.append("expected_direction_must_be_plus_or_minus_one")
    required_behavior_text = (
        "stimulus_id",
        "pair_id",
        "world_id",
        "split",
        "model_id",
        "template_family",
        "lexicon_family",
        "representation_family",
        "rewrite_family",
        "context_arm",
        "expected_post_winner",
        "W",
        *table_contract["surface_categorical_columns"],
        *table_contract["relation_categorical_columns"],
    )
    for column in sorted(set(required_behavior_text)):
        if behavior[column].isna().any() or (behavior[column].astype(str).str.len() == 0).any():
            errors.append(f"behavior_text_column_invalid:{column}")
    for frame_name, frame, columns in (
        (
            "representation",
            representation,
            ("relation_alignment", "expected_direction"),
        ),
        ("causal", causal, ("causal_effect", "expected_direction")),
    ):
        for column in columns:
            converted = pd.to_numeric(frame[column], errors="coerce")
            if converted.isna().any() or not np.isfinite(converted.to_numpy(dtype=float)).all():
                errors.append(f"{frame_name}_numeric_column_invalid:{column}")
        expected = set(pd.to_numeric(frame["expected_direction"], errors="coerce").dropna().unique())
        if not expected.issubset({-1, 1}):
            errors.append(f"{frame_name}_expected_direction_must_be_plus_or_minus_one")

    component_hash = manifest.get("analysis_freeze", {}).get(
        "component_selection_freeze_sha256"
    )
    if set(causal["component_selection_freeze_sha256"].astype(str)) != {component_hash}:
        errors.append("causal_component_selection_freeze_hash_mismatch")
    if set(causal["comparison_arm"].astype(str)) != set(CAUSAL_ARMS):
        errors.append("causal_arm_set_mismatch")
    arm_counts = causal.groupby("stimulus_id")["comparison_arm"].agg(
        lambda values: set(values.astype(str))
    )
    if any(arms != set(CAUSAL_ARMS) for arms in arm_counts):
        errors.append("causal_arm_crossing_incomplete")

    minimum_worlds = int(contract["analysis"]["minimum_worlds_per_model_split"])
    for model_id in sorted(observed_models):
        local: list[str] = []
        model_behavior = behavior[behavior["model_id"].astype(str) == model_id].copy()
        if set(model_behavior["split"].astype(str)) != set(SPLITS):
            local.append("split_set_mismatch")
        for split in SPLITS:
            rows = model_behavior[model_behavior["split"].astype(str) == split]
            if rows["world_id"].nunique() < minimum_worlds:
                local.append(f"too_few_worlds:{split}")
            if rows["H"].nunique() < 2:
                local.append(f"binary_H_class_missing:{split}")
            if rows["W"].nunique() < 2:
                local.append(f"multinomial_W_class_missing:{split}")
        discovery_classes = set(
            model_behavior[model_behavior["split"] == "discovery"]["W"].astype(str)
        )
        other_classes = set(
            model_behavior[model_behavior["split"] != "discovery"]["W"].astype(str)
        )
        if not other_classes.issubset(discovery_classes):
            local.append("W_class_not_seen_in_discovery")
        split_worlds = {
            split: set(
                model_behavior[model_behavior["split"].astype(str) == split][
                    "world_id"
                ].astype(str)
            )
            for split in SPLITS
        }
        if any(
            split_worlds[left] & split_worlds[right]
            for index, left in enumerate(SPLITS)
            for right in SPLITS[index + 1 :]
        ):
            local.append("world_id_not_disjoint")
        for axis in TRANSFER_AXES:
            train_values = set(
                model_behavior[model_behavior["split"] != "locked_test"][axis].astype(str)
            )
            locked_values = set(
                model_behavior[model_behavior["split"] == "locked_test"][axis].astype(str)
            )
            if train_values & locked_values:
                local.append(f"{axis}_not_disjoint")
        for pair_id, pair_rows in model_behavior.groupby("pair_id", sort=False):
            if set(pair_rows["context_arm"].astype(str)) != set(CONTEXT_ARMS) or len(
                pair_rows
            ) != 2:
                local.append(f"context_pair_incomplete:{pair_id}")
            if pair_rows["expected_direction"].nunique() != 1:
                local.append(f"context_pair_direction_inconsistent:{pair_id}")
            if pair_rows["expected_post_winner"].nunique() != 1:
                local.append(f"context_pair_target_winner_inconsistent:{pair_id}")
        if local:
            per_model[model_id] = sorted(set(local))
    return sorted(set(errors)), per_model


def _make_preprocessor(
    numeric_columns: Sequence[str], categorical_columns: Sequence[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), list(numeric_columns)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical_columns),
            ),
        ],
        remainder="drop",
    )


def _make_model(
    target: str,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    regularization: float,
) -> Pipeline:
    if target in {"H", "W"}:
        estimator = LogisticRegression(
            C=float(regularization),
            solver="lbfgs",
            max_iter=3000,
            random_state=20261120,
        )
    else:
        estimator = Ridge(alpha=float(regularization))
    return Pipeline(
        [
            ("preprocess", _make_preprocessor(numeric_columns, categorical_columns)),
            ("estimator", estimator),
        ]
    )


def _classification_row_loss(model: Pipeline, frame: pd.DataFrame, target: str) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(frame), dtype=float)
    classes = [str(value) for value in model.named_steps["estimator"].classes_]
    index = {label: position for position, label in enumerate(classes)}
    labels = frame[target].astype(str).tolist()
    if any(label not in index for label in labels):
        raise GateDG6InputError(f"{target}: evaluation class absent from discovery fit")
    selected = np.asarray(
        [probabilities[row, index[label]] for row, label in enumerate(labels)], dtype=float
    )
    return -np.log(np.clip(selected, 1e-15, 1.0))


def _row_loss(model: Pipeline, frame: pd.DataFrame, target: str) -> np.ndarray:
    if target in {"H", "W"}:
        return _classification_row_loss(model, frame, target)
    predictions = np.asarray(model.predict(frame), dtype=float)
    observed = pd.to_numeric(frame[target], errors="raise").to_numpy(dtype=float)
    return np.square(observed - predictions)


def _tune_and_fit(
    target: str,
    discovery: pd.DataFrame,
    validation: pd.DataFrame,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    grid: Sequence[float],
) -> tuple[Pipeline, float, list[dict[str, float]]]:
    history: list[dict[str, float]] = []
    best_value: float | None = None
    best_loss = float("inf")
    for value in sorted(float(item) for item in grid):
        model = _make_model(target, numeric_columns, categorical_columns, value)
        y_discovery = (
            discovery[target].astype(str)
            if target == "W"
            else pd.to_numeric(discovery[target], errors="raise")
        )
        model.fit(discovery, y_discovery)
        losses = _row_loss(model, validation, target)
        loss = float(np.mean(losses))
        history.append({"regularization": value, "validation_loss": loss})
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_value = value
    if best_value is None:
        raise GateDG6InputError(f"{target}: no valid regularization candidate")
    combined = pd.concat([discovery, validation], ignore_index=True)
    final_model = _make_model(
        target, numeric_columns, categorical_columns, best_value
    )
    y_combined = (
        combined[target].astype(str)
        if target == "W"
        else pd.to_numeric(combined[target], errors="raise")
    )
    final_model.fit(combined, y_combined)
    return final_model, best_value, history


def _cluster_bootstrap_interval(
    values: np.ndarray,
    clusters: Sequence[str],
    *,
    resamples: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    frame = pd.DataFrame({"value": values, "cluster": list(clusters)})
    grouped = {
        str(cluster): rows["value"].to_numpy(dtype=float)
        for cluster, rows in frame.groupby("cluster", sort=True)
    }
    keys = sorted(grouped)
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples, dtype=float)
    for index in range(resamples):
        selected = rng.choice(keys, size=len(keys), replace=True)
        samples[index] = float(
            np.mean(np.concatenate([grouped[str(key)] for key in selected]))
        )
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(samples, tail)), float(np.quantile(samples, 1.0 - tail))


def _hierarchy_permutation_p_value(
    fitted: FittedTarget,
    locked: pd.DataFrame,
    relation_columns: Sequence[str],
    *,
    resamples: int,
    seed: int,
) -> tuple[float, list[float]]:
    observed = float(np.mean(fitted.row_advantage))
    rng = np.random.default_rng(seed)
    null_statistics: list[float] = []
    group_indices = [
        group.index.to_numpy()
        for _, group in locked.groupby("world_id", sort=True)
    ]
    for _ in range(resamples):
        permuted = locked.copy()
        for indices in group_indices:
            source = locked.loc[indices, relation_columns].to_numpy(copy=True)
            permuted.loc[indices, relation_columns] = source[rng.permutation(len(source))]
        relation_loss = _row_loss(fitted.relation_model, permuted, fitted.target)
        statistic = float(np.mean(fitted.surface_loss - relation_loss))
        null_statistics.append(statistic)
    p_value = (1.0 + sum(value >= observed for value in null_statistics)) / (
        resamples + 1.0
    )
    return float(p_value), null_statistics


def _fit_relation_models(
    model_behavior: pd.DataFrame, contract: Mapping[str, Any]
) -> tuple[dict[str, FittedTarget], dict[str, Any]]:
    table = contract["table_contract"]
    analysis = contract["analysis"]
    thresholds = contract["thresholds"]
    surface_numeric = table["surface_numeric_columns"]
    surface_categorical = table["surface_categorical_columns"]
    relation_numeric = table["relation_numeric_columns"]
    relation_categorical = table["relation_categorical_columns"]
    relation_columns = relation_numeric + relation_categorical
    discovery = model_behavior[model_behavior["split"] == "discovery"].copy()
    validation = model_behavior[model_behavior["split"] == "validation"].copy()
    locked = model_behavior[model_behavior["split"] == "locked_test"].copy()
    grid = analysis["regularization_grid"]
    fitted: dict[str, FittedTarget] = {}
    reports: dict[str, Any] = {}
    for target_index, target in enumerate(TARGETS):
        surface_model, surface_value, surface_history = _tune_and_fit(
            target,
            discovery,
            validation,
            surface_numeric,
            surface_categorical,
            grid,
        )
        relation_model, relation_value, relation_history = _tune_and_fit(
            target,
            discovery,
            validation,
            surface_numeric + relation_numeric,
            surface_categorical + relation_categorical,
            grid,
        )
        surface_loss = _row_loss(surface_model, locked, target)
        relation_loss = _row_loss(relation_model, locked, target)
        advantage = surface_loss - relation_loss
        fitted_target = FittedTarget(
            target=target,
            surface_model=surface_model,
            relation_model=relation_model,
            surface_regularization=surface_value,
            relation_regularization=relation_value,
            surface_loss=surface_loss,
            relation_loss=relation_loss,
            row_advantage=advantage,
        )
        fitted[target] = fitted_target
        low, high = _cluster_bootstrap_interval(
            advantage,
            locked["world_id"].astype(str).tolist(),
            resamples=int(analysis["world_cluster_bootstrap_resamples"]),
            seed=int(analysis["world_cluster_bootstrap_seed"]) + target_index,
            confidence=float(analysis["confidence_level"]),
        )
        permutation_p, null_statistics = _hierarchy_permutation_p_value(
            fitted_target,
            locked,
            relation_columns,
            resamples=int(analysis["hierarchy_permutation_resamples"]),
            seed=int(analysis["hierarchy_permutation_seed"]) + target_index,
        )
        advantage_pass = low > float(thresholds["relation_advantage_lcb_min"])
        permutation_pass = permutation_p <= float(
            thresholds["hierarchy_permutation_alpha"]
        )
        reports[target] = {
            "metric": "log_loss" if target in {"H", "W"} else "mean_squared_error",
            "surface_validation_grid": surface_history,
            "relation_validation_grid": relation_history,
            "selected_surface_regularization": surface_value,
            "selected_relation_regularization": relation_value,
            "locked_surface_loss": float(np.mean(surface_loss)),
            "locked_relation_loss": float(np.mean(relation_loss)),
            "locked_test_advantage": float(np.mean(advantage)),
            "advantage_world_bootstrap_ci": [low, high],
            "advantage_lcb_pass": advantage_pass,
            "hierarchy_permutation_p_value": permutation_p,
            "hierarchy_permutation_resamples": len(null_statistics),
            "hierarchy_permutation_null_mean": float(np.mean(null_statistics)),
            "hierarchy_permutation_pass": permutation_pass,
            "pass": bool(advantage_pass and permutation_pass),
        }
    return fitted, {
        "surface_columns": surface_numeric + surface_categorical,
        "relation_columns": relation_columns,
        "surface_baseline_is_complete": True,
        "targets": reports,
        "pass": all(reports[target]["pass"] for target in TARGETS),
    }


def _transfer_report(
    model_behavior: pd.DataFrame,
    fitted: Mapping[str, FittedTarget],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    locked = model_behavior[model_behavior["split"] == "locked_test"].reset_index(drop=True)
    training = model_behavior[model_behavior["split"] != "locked_test"]
    minimum_rows = int(contract["analysis"]["minimum_rows_per_transfer_slice"])
    minimum_advantage = float(contract["thresholds"]["transfer_slice_advantage_min"])
    report: dict[str, Any] = {}
    for axis in TRANSFER_AXES:
        train_values = set(training[axis].astype(str))
        locked_values = sorted(set(locked[axis].astype(str)))
        disjoint = not bool(train_values & set(locked_values))
        slices: dict[str, Any] = {}
        for value in locked_values:
            mask = locked[axis].astype(str).to_numpy() == value
            target_advantages = {
                target: float(np.mean(fitted[target].row_advantage[mask]))
                for target in TARGETS
            }
            enough_rows = int(mask.sum()) >= minimum_rows
            slices[value] = {
                "row_count": int(mask.sum()),
                "target_advantages": target_advantages,
                "pass": bool(
                    enough_rows
                    and all(
                        advantage > minimum_advantage
                        for advantage in target_advantages.values()
                    )
                ),
            }
        report[axis] = {
            "training_values": sorted(train_values),
            "locked_values": locked_values,
            "disjoint": disjoint,
            "slices": slices,
            "pass": bool(disjoint and slices and all(item["pass"] for item in slices.values())),
        }
    report["all_required_axes_pass"] = all(report[axis]["pass"] for axis in TRANSFER_AXES)
    return report


def _paired_context_rows(frame: pd.DataFrame, value_columns: Sequence[str]) -> pd.DataFrame:
    locked = (
        frame[frame["split"].astype(str) == "locked_test"].copy()
        if "split" in frame.columns
        else frame.copy()
    )
    metadata = (
        locked.groupby("pair_id", sort=True)
        .agg(
            model_id=("model_id", "first"),
            world_id=("world_id", "first"),
            expected_direction=("expected_direction", "first"),
        )
        .reset_index()
    )
    pieces = [metadata]
    for column in value_columns:
        pivot = locked.pivot(index="pair_id", columns="context_arm", values=column)
        pivot = pivot.rename(
            columns={
                "baseline": f"{column}_baseline",
                "regrouped": f"{column}_regrouped",
            }
        ).reset_index()
        pieces.append(pivot)
    result = pieces[0]
    for piece in pieces[1:]:
        result = result.merge(piece, on="pair_id", how="inner", validate="one_to_one")
    return result


def _context_linkage_report(
    model_behavior: pd.DataFrame,
    model_representation: pd.DataFrame,
    model_causal: pd.DataFrame,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    thresholds = contract["thresholds"]
    behavior_pairs = _paired_context_rows(model_behavior, ("H", "W", "V"))
    locked_behavior = model_behavior[model_behavior["split"] == "locked_test"]
    targets = (
        locked_behavior.groupby("pair_id", sort=True)["expected_post_winner"]
        .first()
        .astype(str)
    )
    behavior_pairs["target_winner"] = behavior_pairs["pair_id"].map(targets)
    direction = pd.to_numeric(behavior_pairs["expected_direction"]).to_numpy(dtype=float)
    h_delta = (
        pd.to_numeric(behavior_pairs["H_regrouped"]).to_numpy(dtype=float)
        - pd.to_numeric(behavior_pairs["H_baseline"]).to_numpy(dtype=float)
    ) * direction
    v_delta = (
        pd.to_numeric(behavior_pairs["V_regrouped"]).to_numpy(dtype=float)
        - pd.to_numeric(behavior_pairs["V_baseline"]).to_numpy(dtype=float)
    ) * direction
    w_gain = np.asarray(
        [
            int(str(post) == str(target)) - int(str(pre) == str(target))
            for pre, post, target in zip(
                behavior_pairs["W_baseline"],
                behavior_pairs["W_regrouped"],
                behavior_pairs["target_winner"],
                strict=True,
            )
        ],
        dtype=float,
    )
    behavior_pass = bool(
        float(np.mean(v_delta)) > float(thresholds["directional_behavior_V_change_min"])
        and float(np.mean(h_delta)) >= float(thresholds["directional_H_change_min"])
        and float(np.mean(w_gain)) > float(thresholds["exact_W_target_gain_min"])
    )

    representation_pairs = _paired_context_rows(
        model_representation, ("relation_alignment",)
    )
    rep_direction = pd.to_numeric(
        representation_pairs["expected_direction"]
    ).to_numpy(dtype=float)
    representation_delta = (
        pd.to_numeric(
            representation_pairs["relation_alignment_regrouped"]
        ).to_numpy(dtype=float)
        - pd.to_numeric(
            representation_pairs["relation_alignment_baseline"]
        ).to_numpy(dtype=float)
    ) * rep_direction
    representation_pass = float(np.mean(representation_delta)) > float(
        thresholds["directional_representation_change_min"]
    )

    locked_causal = model_causal[model_causal["split"] == "locked_test"].copy()
    causal_pivot = locked_causal.pivot(
        index=[
            "pair_id",
            "model_id",
            "world_id",
            "context_arm",
            "expected_direction",
        ],
        columns="comparison_arm",
        values="causal_effect",
    ).reset_index()
    control_directional_changes: dict[str, np.ndarray] = {}
    control_post_lifts: dict[str, np.ndarray] = {}
    causal_pair_base: pd.DataFrame | None = None
    for control in MATCHED_CONTROLS:
        causal_pivot[f"lift_{control}"] = (
            pd.to_numeric(causal_pivot["selected"]) - pd.to_numeric(causal_pivot[control])
        )
        paired = _paired_context_rows(causal_pivot, (f"lift_{control}",))
        local_direction = pd.to_numeric(paired["expected_direction"]).to_numpy(dtype=float)
        change = (
            pd.to_numeric(paired[f"lift_{control}_regrouped"]).to_numpy(dtype=float)
            - pd.to_numeric(paired[f"lift_{control}_baseline"]).to_numpy(dtype=float)
        ) * local_direction
        control_directional_changes[control] = change
        control_post_lifts[control] = pd.to_numeric(
            paired[f"lift_{control}_regrouped"]
        ).to_numpy(dtype=float)
        if causal_pair_base is None:
            causal_pair_base = paired[["pair_id"]].copy()
    causal_pass = all(
        float(np.mean(control_directional_changes[control]))
        > float(thresholds["directional_selected_minus_control_change_min"])
        and float(np.mean(control_post_lifts[control]))
        > float(thresholds["selected_minus_each_control_locked_mean_min"])
        for control in MATCHED_CONTROLS
    )

    behavior_for_merge = pd.DataFrame(
        {"pair_id": behavior_pairs["pair_id"], "behavior_delta": v_delta}
    )
    representation_for_merge = pd.DataFrame(
        {
            "pair_id": representation_pairs["pair_id"],
            "representation_delta": representation_delta,
        }
    )
    if causal_pair_base is None:
        causal_for_merge = pd.DataFrame(columns=["pair_id", "causal_delta"])
    else:
        causal_matrix = np.column_stack(
            [control_directional_changes[control] for control in MATCHED_CONTROLS]
        )
        causal_for_merge = causal_pair_base.assign(
            causal_delta=np.min(causal_matrix, axis=1)
        )
    linked = behavior_for_merge.merge(
        representation_for_merge, on="pair_id", validate="one_to_one"
    ).merge(causal_for_merge, on="pair_id", validate="one_to_one")
    positive_agreement = float(
        np.mean(
            (linked["behavior_delta"].to_numpy(dtype=float) > 0)
            & (linked["representation_delta"].to_numpy(dtype=float) > 0)
            & (linked["causal_delta"].to_numpy(dtype=float) > 0)
        )
    )
    agreement_pass = positive_agreement >= float(
        thresholds["three_way_positive_sign_agreement_min"]
    )
    coherent = bool(
        behavior_pass
        and representation_pass
        and causal_pass
        and agreement_pass
    )
    return {
        "pair_count": int(len(linked)),
        "behavior": {
            "mean_directional_H_change": float(np.mean(h_delta)),
            "mean_exact_W_target_gain": float(np.mean(w_gain)),
            "mean_directional_V_change": float(np.mean(v_delta)),
        },
        "representation": {
            "mean_directional_relation_alignment_change": float(
                np.mean(representation_delta)
            )
        },
        "causal": {
            "mean_directional_selected_minus_control_change": {
                control: float(np.mean(control_directional_changes[control]))
                for control in MATCHED_CONTROLS
            },
            "mean_regrouped_selected_minus_control": {
                control: float(np.mean(control_post_lifts[control]))
                for control in MATCHED_CONTROLS
            },
            "controls_reported_separately": True,
        },
        "three_way_positive_sign_agreement": positive_agreement,
        "behavior_direction_pass": behavior_pass,
        "representation_direction_pass": bool(representation_pass),
        "causal_direction_pass": bool(causal_pass),
        "three_way_sign_agreement_pass": bool(agreement_pass),
        "coherent_three_way_linkage_pass": coherent,
    }


def _scientific_eligibility(
    contract: Mapping[str, Any],
    manifest: Mapping[str, Any],
    manifest_audit: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    authorized, reasons = _contract_authorized(contract)
    scientific_errors = list(manifest_audit.get("scientific_authorization_errors", []))
    reasons.extend(scientific_errors)
    if manifest.get("fixture") is not False:
        reasons.append("fixture_cannot_be_scientific_evidence")
    if int(contract["analysis"]["hierarchy_permutation_resamples"]) < int(
        contract["analysis"]["minimum_scientific_permutation_resamples"]
    ):
        reasons.append("hierarchy_permutation_resamples_below_scientific_minimum")
    return bool(authorized and not reasons), sorted(set(reasons))


def _empty_model_result(model_id: str, errors: Sequence[str]) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "validation_errors": sorted(set(errors)),
        "relation_beyond_surface": {"pass": False, "targets": {}},
        "context_linkage": {
            "behavior_direction_pass": False,
            "representation_direction_pass": False,
            "causal_direction_pass": False,
            "coherent_three_way_linkage_pass": False,
        },
        "heldout_transfer": {
            axis: {"pass": False, "slices": {}} for axis in TRANSFER_AXES
        }
        | {"all_required_axes_pass": False},
        "diagnostic_gate_d_pass": False,
        "diagnostic_gate_g6_pass": False,
        "scientific_gate_d_pass": False,
        "scientific_gate_g6_pass": False,
        "claim_boundary": [
            "geometry_alone_cannot_promote_mechanistic_claim",
            "no_pretraining_origin_claim",
            "no_universal_or_pooled_model_claim",
        ],
    }


def _top_level_verdict(
    *,
    contract_path: Path,
    manifest_path: Path,
    manifest: Mapping[str, Any] | None,
    validation_errors: Sequence[str],
    model_results: Mapping[str, Any],
    scientific_eligible: bool,
    scientific_reasons: Sequence[str],
    input_audit: Mapping[str, Any],
) -> dict[str, Any]:
    fixture = manifest.get("fixture") if isinstance(manifest, Mapping) else None
    diagnostic_d = bool(model_results) and all(
        result.get("diagnostic_gate_d_pass") is True for result in model_results.values()
    )
    diagnostic_g6 = bool(model_results) and all(
        result.get("diagnostic_gate_g6_pass") is True for result in model_results.values()
    )
    scientific_d = bool(model_results) and all(
        result.get("scientific_gate_d_pass") is True for result in model_results.values()
    )
    scientific_g6 = bool(model_results) and all(
        result.get("scientific_gate_g6_pass") is True for result in model_results.values()
    )
    claim_eligible = bool(
        scientific_eligible and not validation_errors and bool(model_results)
    )
    if claim_eligible and scientific_g6:
        allowed_claim = (
            "For each separately reported named immutable checkpoint, a transferable "
            "source relation passed the frozen Gate-D/G6 criteria under the evaluated "
            "prompts."
        )
    elif claim_eligible and scientific_d:
        allowed_claim = (
            "The named checkpoints passed Gate D under the evaluated prompts, but the "
            "registered G6 transfer conjunction failed; report the failed transfer "
            "boundary without an invariant-schema claim."
        )
    elif claim_eligible:
        allowed_claim = (
            "The authorized fixed-checkpoint evidence yields a claim-eligible negative "
            "Gate-D/G6 result; reject the tested source-structure account and report "
            "each named checkpoint separately."
        )
    else:
        allowed_claim = (
            "No Gate-D/G6 scientific claim is licensed; retain only software-test or "
            "otherwise non-claim-eligible per-model diagnostics."
        )
    return {
        "schema_version": "acl2027_gate_d_g6_structural_context_verdict_v1",
        "artifact_type": "acl2027_gate_d_g6_structural_context_verdict",
        "evidence_class": (
            "real_fixed_checkpoint_structural_context_linkage_analysis"
            if claim_eligible
            else "gate_d_g6_diagnostic_or_incomplete"
        ),
        "claim_eligible": claim_eligible,
        "fixture": fixture,
        "target_model_parameters_updated": False,
        "contract": {
            "path": str(contract_path),
            "sha256": sha256(contract_path) if contract_path.is_file() else None,
        },
        "run_manifest": {
            "path": str(manifest_path),
            "sha256": sha256(manifest_path) if manifest_path.is_file() else None,
        },
        "input_audit": dict(input_audit),
        "validation_errors": sorted(set(validation_errors)),
        "scientific_eligibility": {
            "eligible": scientific_eligible,
            "reasons": sorted(set(scientific_reasons)),
        },
        "model_results": dict(model_results),
        "named_panel_conjunction": {
            "meaning": "Logical completion across the exact named model panel; not a pooled effect estimate and not a universal model claim.",
            "diagnostic_gate_d_all_models_pass": diagnostic_d,
            "diagnostic_gate_g6_all_models_pass": diagnostic_g6,
            "scientific_gate_d_all_models_pass": scientific_d,
            "scientific_gate_g6_all_models_pass": scientific_g6,
        },
        "pooled_universal_effect_reported": False,
        "universal_effect_claim_allowed": False,
        "allowed_claim": allowed_claim,
        "forbidden_claims": [
            "pretraining created the source relation",
            "geometry alone establishes a mechanism or schema",
            "a pooled average is a universal source-routing effect",
            "fixture success is scientific evidence",
        ],
    }


def analyze_gate_d_g6(
    contract_path: Path, run_manifest_path: Path, repo_root: Path
) -> dict[str, Any]:
    contract = load_json(contract_path)
    contract_errors = validate_contract(contract)
    if contract_errors:
        return _top_level_verdict(
            contract_path=contract_path,
            manifest_path=run_manifest_path,
            manifest=None,
            validation_errors=contract_errors,
            model_results={},
            scientific_eligible=False,
            scientific_reasons=["contract_validation_failed"],
            input_audit={},
        )
    manifest = load_json(run_manifest_path)
    manifest_errors, paths, manifest_audit = _manifest_audit(
        manifest, contract, contract_path, repo_root
    )
    scientific_eligible, scientific_reasons = _scientific_eligibility(
        contract, manifest, manifest_audit
    )
    model_ids = manifest_audit.get("model_ids", [])
    if manifest_errors:
        results = {
            model_id: _empty_model_result(
                model_id,
                [
                    error
                    for error in manifest_errors
                    if error.startswith(f"{model_id}:")
                ]
                or ["top_level_manifest_or_input_audit_failed"],
            )
            for model_id in model_ids
        }
        return _top_level_verdict(
            contract_path=contract_path,
            manifest_path=run_manifest_path,
            manifest=manifest,
            validation_errors=manifest_errors,
            model_results=results,
            scientific_eligible=False,
            scientific_reasons=scientific_reasons + ["manifest_or_input_audit_failed"],
            input_audit=manifest_audit,
        )

    behavior = load_table(paths["behavior"])
    representation = load_table(paths["representation"])
    causal = load_table(paths["causal"])
    table_errors, per_model_errors = _validate_tables(
        behavior, representation, causal, contract, manifest
    )
    if table_errors:
        results = {
            model_id: _empty_model_result(model_id, table_errors) for model_id in model_ids
        }
        return _top_level_verdict(
            contract_path=contract_path,
            manifest_path=run_manifest_path,
            manifest=manifest,
            validation_errors=table_errors,
            model_results=results,
            scientific_eligible=False,
            scientific_reasons=scientific_reasons + ["table_validation_failed"],
            input_audit=manifest_audit,
        )

    model_results: dict[str, Any] = {}
    for model_id in model_ids:
        model_behavior = behavior[behavior["model_id"].astype(str) == model_id].copy()
        model_representation = representation[
            representation["model_id"].astype(str) == model_id
        ].copy()
        model_causal = causal[causal["model_id"].astype(str) == model_id].copy()
        local_errors = list(per_model_errors.get(model_id, []))
        try:
            fitted, relation_report = _fit_relation_models(model_behavior, contract)
            transfer_report = _transfer_report(model_behavior, fitted, contract)
            context_report = _context_linkage_report(
                model_behavior, model_representation, model_causal, contract
            )
        except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
            local_errors.append(f"analysis_failure:{type(exc).__name__}:{exc}")
            model_results[model_id] = _empty_model_result(model_id, local_errors)
            continue
        gate_d_diagnostic = bool(
            not local_errors
            and relation_report["pass"]
            and context_report["coherent_three_way_linkage_pass"]
        )
        gate_g6_diagnostic = bool(
            gate_d_diagnostic
            and transfer_report["all_required_axes_pass"]
            and context_report["causal_direction_pass"]
        )
        scientific_d = bool(scientific_eligible and gate_d_diagnostic)
        scientific_g6 = bool(scientific_eligible and gate_g6_diagnostic and scientific_d)
        model_results[model_id] = {
            "model_id": model_id,
            "validation_errors": sorted(set(local_errors)),
            "relation_beyond_surface": relation_report,
            "context_linkage": context_report,
            "heldout_transfer": transfer_report,
            "diagnostic_gate_d_pass": gate_d_diagnostic,
            "diagnostic_gate_g6_pass": gate_g6_diagnostic,
            "scientific_gate_d_pass": scientific_d,
            "scientific_gate_g6_pass": scientific_g6,
            "claim_boundary": [
                "geometry_alone_cannot_promote_mechanistic_claim",
                "no_pretraining_origin_claim",
                "no_universal_or_pooled_model_claim",
                "fixed_checkpoint_and_evaluated_prompt_boundary_only",
            ],
        }
    validation_errors = list(table_errors)
    for model_id, errors in per_model_errors.items():
        validation_errors.extend(f"{model_id}:{error}" for error in errors)
    return _top_level_verdict(
        contract_path=contract_path,
        manifest_path=run_manifest_path,
        manifest=manifest,
        validation_errors=validation_errors,
        model_results=model_results,
        scientific_eligible=scientific_eligible,
        scientific_reasons=scientific_reasons,
        input_audit=manifest_audit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(
        "Running CPU-only Gate-D/G6 analysis on materialized evidence; no model "
        "execution, training, activation extraction, or intervention is performed."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exit_code = 0
    try:
        verdict = analyze_gate_d_g6(
            args.contract, args.run_manifest, args.repo_root
        )
    except (OSError, json.JSONDecodeError, GateDG6InputError) as exc:
        exit_code = 2
        verdict = {
            "schema_version": "acl2027_gate_d_g6_structural_context_verdict_v1",
            "artifact_type": "acl2027_gate_d_g6_structural_context_verdict",
            "evidence_class": "gate_d_g6_validator_failure",
            "claim_eligible": False,
            "target_model_parameters_updated": False,
            "model_results": {},
            "pooled_universal_effect_reported": False,
            "universal_effect_claim_allowed": False,
            "fatal_error": f"{type(exc).__name__}: {exc}",
        }
    args.output.write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "claim_eligible": verdict.get("claim_eligible", False),
                "model_count": len(verdict.get("model_results", {})),
            },
            indent=2,
        )
    )
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
