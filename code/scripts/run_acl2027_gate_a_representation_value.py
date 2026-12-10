#!/usr/bin/env python3
"""Run the fail-closed ACL 2027 Gate-A representation-value analysis.

The runner has a deliberately narrow scientific role.  It asks whether a
pre-output activation matrix adds locked-test predictive value for binary
hidden failure (``H``) and the exact multinomial winner (``W``) beyond a
complete behavioral/surface baseline.  Model selection uses discovery rows
and validation rows only; locked-test outcomes are evaluated only after a
selection record has been serialized and hashed in memory.

The program can be exercised on fixtures, but fixture or unauthorized runs
can never pass Gate A.  A claim-eligible decision additionally requires a
separate frozen authorization contract whose hashes match all three inputs.
No mock activations are generated and no model is scored by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SCHEMA_VERSION = "acl2027_gate_a_representation_value_v1"
AUTHORIZATION_SCHEMA = "acl2027_gate_a_authorization_v1"
SPLITS = ("discovery", "validation", "locked_test")
TRANSFER_AXES = ("lexicon_family", "template_family", "rewrite_family")
ID_COLUMNS = (
    "stimulus_id",
    "world_id",
    "split",
    "template_family",
    "lexicon_family",
    "rewrite_family",
)
REQUIRED_NUMERIC_SURFACE = (
    "pairwise_margin",
    "answer_token_length",
    "answer_token_frequency",
    "mention_count",
    "mention_position",
)
REQUIRED_CATEGORICAL_SURFACE = (
    "template_family",
    "lexicon_family",
    "evidence_order",
)
DEFAULT_SURFACE_COLUMNS = REQUIRED_NUMERIC_SURFACE + REQUIRED_CATEGORICAL_SURFACE
TARGETS = ("H", "W")
CALIBRATION_BINS = 10
DISCOVERY_CROSSFIT_MAX_FOLDS = 5
SOURCE_FREQUENCY_QUANTILE_BINS = 4


class InputValidationError(ValueError):
    """Raised when a scientific input fails a fail-closed invariant."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def json_scalar(value: Any) -> Any:
    """Convert NumPy/pandas scalars into JSON-safe Python values."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".jsonl", ".ndjson"}:
        frame = pd.read_json(path, lines=True)
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            payload = payload["rows"]
        if not isinstance(payload, list):
            raise InputValidationError(f"{path}: JSON table must be a list or {{rows: [...]}}")
        frame = pd.DataFrame(payload)
    else:
        raise InputValidationError(f"Unsupported table extension for {path}")
    if frame.empty:
        raise InputValidationError(f"{path}: table is empty")
    return frame


def load_activation_npz(path: Path) -> tuple[list[str], dict[str, np.ndarray], dict[str, Any]]:
    """Load matrices keyed by layer with a shared stimulus-id axis.

    Required key: ``stimulus_id``.  Every other non-metadata key must be a
    finite two-dimensional matrix with one row per stimulus.  The optional
    scalar ``metadata_json`` key may contain extraction provenance.
    """

    with np.load(path, allow_pickle=False) as archive:
        if "stimulus_id" not in archive.files:
            raise InputValidationError("activation NPZ is missing stimulus_id")
        stimulus_ids = [str(value) for value in archive["stimulus_id"].tolist()]
        if len(stimulus_ids) != len(set(stimulus_ids)):
            raise InputValidationError("activation stimulus_id values must be unique")
        metadata: dict[str, Any] = {}
        if "metadata_json" in archive.files:
            raw = archive["metadata_json"]
            if raw.ndim != 0:
                raise InputValidationError("metadata_json must be a scalar JSON string")
            try:
                metadata = json.loads(str(raw.item()))
            except json.JSONDecodeError as exc:
                raise InputValidationError("metadata_json is invalid JSON") from exc
            if not isinstance(metadata, dict):
                raise InputValidationError("metadata_json must decode to an object")

        layers: dict[str, np.ndarray] = {}
        for key in archive.files:
            if key in {"stimulus_id", "metadata_json"}:
                continue
            matrix = np.asarray(archive[key], dtype=np.float64)
            if matrix.ndim != 2:
                raise InputValidationError(f"activation layer {key!r} must be two-dimensional")
            if matrix.shape[0] != len(stimulus_ids):
                raise InputValidationError(
                    f"activation layer {key!r} has {matrix.shape[0]} rows; "
                    f"expected {len(stimulus_ids)}"
                )
            if matrix.shape[1] < 1 or not np.isfinite(matrix).all():
                raise InputValidationError(f"activation layer {key!r} is empty or non-finite")
            layers[key] = matrix
    if not layers:
        raise InputValidationError("activation NPZ contains no layer matrices")
    return stimulus_ids, dict(sorted(layers.items())), metadata


def parse_grid(raw: str, *, positive: bool = True) -> list[float]:
    try:
        values = sorted({float(value.strip()) for value in raw.split(",")})
    except ValueError as exc:
        raise InputValidationError(f"Invalid numeric grid: {raw}") from exc
    if not values or any(not math.isfinite(value) for value in values):
        raise InputValidationError("numeric grid must contain finite values")
    if positive and any(value <= 0 for value in values):
        raise InputValidationError("numeric grid values must be positive")
    return values


def validate_and_align_inputs(
    manifest: pd.DataFrame,
    features: pd.DataFrame,
    activation_ids: Sequence[str],
    layers: Mapping[str, np.ndarray],
    surface_columns: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Validate leakage invariants and align every input by stimulus_id."""

    required_manifest = set(ID_COLUMNS)
    missing = sorted(required_manifest - set(manifest.columns))
    if missing:
        raise InputValidationError(f"manifest missing columns: {missing}")
    required_features = {
        "stimulus_id",
        "world_id",
        "template_family",
        "lexicon_family",
        "rewrite_family",
        "H",
        "W",
        *surface_columns,
    }
    missing = sorted(required_features - set(features.columns))
    if missing:
        raise InputValidationError(f"feature table missing columns: {missing}")

    for name, frame in (("manifest", manifest), ("features", features)):
        if frame["stimulus_id"].isna().any():
            raise InputValidationError(f"{name} has missing stimulus_id")
        frame["stimulus_id"] = frame["stimulus_id"].astype(str)
        if frame["stimulus_id"].duplicated().any():
            raise InputValidationError(f"{name} stimulus_id values must be unique")

    manifest_ids = set(manifest["stimulus_id"])
    feature_ids = set(features["stimulus_id"])
    activation_id_set = set(activation_ids)
    if manifest_ids != feature_ids or manifest_ids != activation_id_set:
        raise InputValidationError(
            "manifest, feature, and activation stimulus-id sets must match exactly"
        )

    observed_splits = set(manifest["split"].astype(str))
    if observed_splits != set(SPLITS):
        raise InputValidationError(
            f"manifest split values must be exactly {list(SPLITS)}; got {sorted(observed_splits)}"
        )

    manifest = manifest.copy()
    features = features.copy()
    for column in ID_COLUMNS:
        if manifest[column].isna().any():
            raise InputValidationError(f"manifest has missing {column}")
        manifest[column] = manifest[column].astype(str)
    for column in ("world_id", *TRANSFER_AXES):
        if features[column].isna().any():
            raise InputValidationError(f"feature table has missing {column}")
        features[column] = features[column].astype(str)

    joined = manifest.merge(
        features,
        on="stimulus_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "__feature"),
    )
    for column in ("world_id", *TRANSFER_AXES):
        other = f"{column}__feature"
        if other in joined and not (joined[column] == joined[other]).all():
            raise InputValidationError(
                f"manifest and feature table disagree on {column}"
            )
        if other in joined:
            joined = joined.drop(columns=other)

    # Simultaneous world/template/lexicon disjointness is a hard Gate-A input
    # invariant.  Rewrite is evaluated as a separate transfer diagnostic.
    overlap_report: dict[str, dict[str, list[str]]] = {}
    for axis in ("world_id", "template_family", "lexicon_family"):
        sets = {
            split: set(joined.loc[joined["split"] == split, axis].astype(str))
            for split in SPLITS
        }
        axis_overlap: dict[str, list[str]] = {}
        for left, right in (
            ("discovery", "validation"),
            ("discovery", "locked_test"),
            ("validation", "locked_test"),
        ):
            values = sorted(sets[left] & sets[right])
            axis_overlap[f"{left}__{right}"] = values
            if values:
                raise InputValidationError(
                    f"{axis} is not split-disjoint for {left}/{right}: {values[:5]}"
                )
        overlap_report[axis] = axis_overlap

    numeric_columns = [
        column
        for column in surface_columns
        if column in REQUIRED_NUMERIC_SURFACE
        or pd.api.types.is_numeric_dtype(joined[column])
    ]
    for column in numeric_columns:
        values = pd.to_numeric(joined[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise InputValidationError(f"surface feature {column!r} must be finite numeric")
        joined[column] = values.astype(float)

    for column in surface_columns:
        if column not in numeric_columns:
            if joined[column].isna().any():
                raise InputValidationError(f"surface feature {column!r} has missing values")
            joined[column] = joined[column].astype(str)

    # Do not inspect locked-test outcomes here.  Selection-label validation is
    # intentionally restricted to discovery and validation; the locked-test
    # target column is opened by ``open_locked_test_labels`` only after the
    # selection record has been frozen and hashed.
    selection_mask = joined["split"].isin(("discovery", "validation"))
    h_values = pd.to_numeric(joined.loc[selection_mask, "H"], errors="coerce")
    if h_values.isna().any() or not set(h_values.astype(int)).issubset({0, 1}):
        raise InputValidationError("discovery/validation H must contain only binary 0/1 labels")
    if not np.allclose(h_values, h_values.astype(int)):
        raise InputValidationError("discovery/validation H must contain integer-valued 0/1 labels")
    joined.loc[selection_mask, "H"] = h_values.astype(int)
    selection_w = joined.loc[selection_mask, "W"]
    if selection_w.isna().any() or (selection_w.astype(str).str.len() == 0).any():
        raise InputValidationError(
            "discovery/validation W must contain non-empty exact winner labels"
        )
    joined.loc[selection_mask, "W"] = selection_w.astype(str)
    w_classes = sorted(
        joined.loc[joined["split"] == "discovery", "W"].astype(str).unique()
    )
    if len(w_classes) < 3:
        raise InputValidationError("W must be multinomial with at least three classes")

    class_counts: dict[str, Any] = {}
    for split in ("discovery", "validation"):
        part = joined[joined["split"] == split]
        h_counts = {
            str(key): int(value)
            for key, value in part["H"].astype(int).value_counts().items()
        }
        w_counts = {
            str(key): int(value)
            for key, value in part["W"].astype(str).value_counts().items()
        }
        if set(part["H"].astype(int)) != {0, 1}:
            raise InputValidationError(f"{split} must contain both H classes")
        if set(part["W"].astype(str)) != set(w_classes):
            raise InputValidationError(
                f"{split} must contain all W classes; expected {w_classes}, got {sorted(w_counts)}"
            )
        if part["world_id"].nunique() < 2:
            raise InputValidationError(f"{split} must contain at least two worlds")
        class_counts[split] = {"H": h_counts, "W": w_counts, "rows": int(len(part))}
    class_counts["locked_test"] = {"status": "unopened_before_selection_freeze"}

    position = {stimulus_id: index for index, stimulus_id in enumerate(activation_ids)}
    row_order = [position[value] for value in joined["stimulus_id"]]
    aligned_layers = {key: value[row_order] for key, value in layers.items()}
    audit = {
        "rows": int(len(joined)),
        "layers": {key: list(value.shape) for key, value in aligned_layers.items()},
        "class_counts": class_counts,
        "w_classes": w_classes,
        "locked_test_labels": {
            "opened": False,
            "selection_sha256_at_open": None,
        },
        "split_disjointness": overlap_report,
        "surface_columns": list(surface_columns),
    }
    return joined.reset_index(drop=True), aligned_layers, audit


def open_locked_test_labels(
    rows: pd.DataFrame,
    w_classes: Sequence[str],
    selection_sha256: str,
    input_audit: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate locked outcomes only after a selection hash exists."""

    if not selection_sha256 or len(selection_sha256) != 64:
        raise InputValidationError("locked-test labels cannot open before selection freeze")
    output = rows.copy()
    mask = output["split"] == "locked_test"
    part = output.loc[mask]
    h_values = pd.to_numeric(part["H"], errors="coerce")
    if h_values.isna().any() or not set(h_values.astype(int)).issubset({0, 1}):
        raise InputValidationError("locked-test H must contain only binary 0/1 labels")
    if not np.allclose(h_values, h_values.astype(int)):
        raise InputValidationError("locked-test H must contain integer-valued 0/1 labels")
    output.loc[mask, "H"] = h_values.astype(int).to_numpy()
    w_values = part["W"]
    if w_values.isna().any() or (w_values.astype(str).str.len() == 0).any():
        raise InputValidationError("locked-test W must contain non-empty exact winner labels")
    output.loc[mask, "W"] = w_values.astype(str).to_numpy()
    checked = output.loc[mask]
    if set(checked["H"].astype(int)) != {0, 1}:
        raise InputValidationError("locked_test must contain both H classes")
    observed_w = set(checked["W"].astype(str))
    if observed_w != set(w_classes):
        raise InputValidationError(
            f"locked_test must contain all W classes; expected {list(w_classes)}, "
            f"got {sorted(observed_w)}"
        )
    input_audit = dict(input_audit)
    class_counts = dict(input_audit["class_counts"])
    class_counts["locked_test"] = {
        "H": {
            str(key): int(value)
            for key, value in checked["H"].astype(int).value_counts().items()
        },
        "W": {
            str(key): int(value)
            for key, value in checked["W"].astype(str).value_counts().items()
        },
        "rows": int(len(checked)),
    }
    input_audit["class_counts"] = class_counts
    input_audit["locked_test_labels"] = {
        "opened": True,
        "selection_sha256_at_open": selection_sha256,
        "opened_after_selection_freeze": True,
    }
    return output, input_audit


def build_surface_preprocessor(
    frame: pd.DataFrame, surface_columns: Sequence[str]
) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric = [
        column
        for column in surface_columns
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    categorical = [column for column in surface_columns if column not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise InputValidationError("surface baseline contains no usable columns")
    return (
        ColumnTransformer(transformers, sparse_threshold=0.0),
        numeric,
        categorical,
    )


@dataclass(frozen=True)
class FeatureMatrices:
    rows: pd.DataFrame
    indices: dict[str, np.ndarray]
    surface: dict[str, np.ndarray]
    activations: dict[str, dict[str, np.ndarray]]
    activation_scalers: dict[str, StandardScaler]
    surface_preprocessor: ColumnTransformer


def prepare_feature_matrices(
    rows: pd.DataFrame,
    layers: Mapping[str, np.ndarray],
    surface_columns: Sequence[str],
) -> FeatureMatrices:
    indices = {
        split: np.flatnonzero(rows["split"].to_numpy() == split) for split in SPLITS
    }
    preprocessor, _, _ = build_surface_preprocessor(
        rows.iloc[indices["discovery"]], surface_columns
    )
    preprocessor.fit(rows.iloc[indices["discovery"]][list(surface_columns)])
    surface = {
        split: np.asarray(
            preprocessor.transform(rows.iloc[index][list(surface_columns)]),
            dtype=np.float64,
        )
        for split, index in indices.items()
    }
    scaled_layers: dict[str, dict[str, np.ndarray]] = {}
    scalers: dict[str, StandardScaler] = {}
    for layer, matrix in layers.items():
        scaler = StandardScaler()
        scaler.fit(matrix[indices["discovery"]])
        scalers[layer] = scaler
        scaled_layers[layer] = {
            split: np.asarray(scaler.transform(matrix[index]), dtype=np.float64)
            for split, index in indices.items()
        }
    return FeatureMatrices(
        rows=rows,
        indices=indices,
        surface=surface,
        activations=scaled_layers,
        activation_scalers=scalers,
        surface_preprocessor=preprocessor,
    )


def labels_for(rows: pd.DataFrame, indices: np.ndarray, target: str) -> np.ndarray:
    if target == "H":
        return rows.iloc[indices][target].to_numpy(dtype=int)
    return rows.iloc[indices][target].astype(str).to_numpy()


def fit_classifier(x: np.ndarray, y: np.ndarray, c_value: float, seed: int) -> LogisticRegression:
    if len(np.unique(y)) < 2:
        raise InputValidationError("classifier training labels contain fewer than two classes")
    model = LogisticRegression(
        C=float(c_value),
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=5000,
        random_state=seed,
    )
    model.fit(x, y)
    return model


def aligned_probabilities(
    model: LogisticRegression, x: np.ndarray, classes: Sequence[Any]
) -> np.ndarray:
    raw = model.predict_proba(x)
    output = np.zeros((len(x), len(classes)), dtype=np.float64)
    class_to_index = {value: index for index, value in enumerate(classes)}
    for source_index, value in enumerate(model.classes_):
        if value not in class_to_index:
            raise InputValidationError(f"model emitted unknown class {value!r}")
        output[:, class_to_index[value]] = raw[:, source_index]
    output = np.clip(output, 1e-15, 1.0)
    output /= output.sum(axis=1, keepdims=True)
    return output


def classwise_ece(
    y: np.ndarray,
    probabilities: np.ndarray,
    classes: Sequence[Any],
    bins: int = CALIBRATION_BINS,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    values: list[float] = []
    for class_index, label in enumerate(classes):
        predicted = probabilities[:, class_index]
        truth = (y == label).astype(float)
        ece = 0.0
        for index in range(bins):
            if index == bins - 1:
                mask = (predicted >= edges[index]) & (predicted <= edges[index + 1])
            else:
                mask = (predicted >= edges[index]) & (predicted < edges[index + 1])
            if mask.any():
                ece += float(mask.mean()) * abs(
                    float(predicted[mask].mean()) - float(truth[mask].mean())
                )
        values.append(ece)
    return float(np.mean(values))


def top_label_ece(
    y: np.ndarray,
    probabilities: np.ndarray,
    classes: Sequence[Any],
    bins: int = CALIBRATION_BINS,
) -> float:
    class_array = np.asarray(classes)
    winner_index = probabilities.argmax(axis=1)
    confidence = probabilities[np.arange(len(probabilities)), winner_index]
    correct = (class_array[winner_index] == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            mask = (confidence >= edges[index]) & (confidence < edges[index + 1])
        if mask.any():
            value += float(mask.mean()) * abs(
                float(confidence[mask].mean()) - float(correct[mask].mean())
            )
    return float(value)


def probability_metrics(
    y: np.ndarray, probabilities: np.ndarray, classes: Sequence[Any]
) -> dict[str, float]:
    class_array = np.asarray(classes)
    predictions = class_array[probabilities.argmax(axis=1)]
    one_hot = np.column_stack([(y == label).astype(float) for label in classes])
    return {
        "log_loss": float(log_loss(y, probabilities, labels=list(classes))),
        "classwise_ece": classwise_ece(y, probabilities, classes),
        "top_label_ece": top_label_ece(y, probabilities, classes),
        "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "accuracy": float(accuracy_score(y, predictions)),
    }


def metric_improvement(
    baseline: Mapping[str, float], augmented: Mapping[str, float]
) -> dict[str, float]:
    return {
        "log_loss": float(baseline["log_loss"] - augmented["log_loss"]),
        "classwise_ece": float(
            baseline["classwise_ece"] - augmented["classwise_ece"]
        ),
        "top_label_ece": float(
            baseline["top_label_ece"] - augmented["top_label_ece"]
        ),
        "brier_score": float(
            baseline["brier_score"] - augmented["brier_score"]
        ),
        "accuracy": float(augmented["accuracy"] - baseline["accuracy"]),
    }


def evaluate_pair(
    y: np.ndarray,
    baseline_probabilities: np.ndarray,
    augmented_probabilities: np.ndarray,
    classes: Sequence[Any],
) -> dict[str, Any]:
    baseline = probability_metrics(y, baseline_probabilities, classes)
    augmented = probability_metrics(y, augmented_probabilities, classes)
    return {
        "baseline": baseline,
        "representation_augmented": augmented,
        "improvement": metric_improvement(baseline, augmented),
    }


def cluster_bootstrap_improvement(
    y: np.ndarray,
    groups: np.ndarray,
    baseline_probabilities: np.ndarray,
    augmented_probabilities: np.ndarray,
    classes: Sequence[Any],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        return {"evaluable": False, "reason": "fewer_than_two_locked_test_worlds"}
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {
        "log_loss": [],
        "classwise_ece": [],
        "brier_score": [],
    }
    for _ in range(resamples):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        index = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        evaluation = evaluate_pair(
            y[index], baseline_probabilities[index], augmented_probabilities[index], classes
        )["improvement"]
        for metric in draws:
            draws[metric].append(float(evaluation[metric]))
    observed = evaluate_pair(
        y, baseline_probabilities, augmented_probabilities, classes
    )["improvement"]
    return {
        "evaluable": True,
        "cluster_unit": "world_id",
        "resamples": int(resamples),
        "seed": int(seed),
        "metrics": {
            metric: {
                "estimate": float(observed[metric]),
                "ci_low": float(np.quantile(values, 0.025)),
                "ci_high": float(np.quantile(values, 0.975)),
            }
            for metric, values in draws.items()
        },
    }


def tune_models(
    matrices: FeatureMatrices,
    target: str,
    classes: Sequence[Any],
    c_grid: Sequence[float],
    seed: int,
) -> tuple[dict[str, Any], LogisticRegression, LogisticRegression]:
    discovery_y = labels_for(matrices.rows, matrices.indices["discovery"], target)
    validation_y = labels_for(matrices.rows, matrices.indices["validation"], target)

    baseline_candidates: list[dict[str, Any]] = []
    baseline_models: dict[float, LogisticRegression] = {}
    for c_value in c_grid:
        model = fit_classifier(
            matrices.surface["discovery"], discovery_y, c_value, seed
        )
        probabilities = aligned_probabilities(
            model, matrices.surface["validation"], classes
        )
        metrics = probability_metrics(validation_y, probabilities, classes)
        baseline_models[float(c_value)] = model
        baseline_candidates.append({"C": float(c_value), **metrics})
    baseline_choice = min(
        baseline_candidates, key=lambda row: (row["log_loss"], row["C"])
    )

    augmented_candidates: list[dict[str, Any]] = []
    augmented_models: dict[tuple[str, float], LogisticRegression] = {}
    for layer, split_matrices in matrices.activations.items():
        discovery_x = np.column_stack(
            [matrices.surface["discovery"], split_matrices["discovery"]]
        )
        validation_x = np.column_stack(
            [matrices.surface["validation"], split_matrices["validation"]]
        )
        for c_value in c_grid:
            model = fit_classifier(discovery_x, discovery_y, c_value, seed)
            probabilities = aligned_probabilities(model, validation_x, classes)
            metrics = probability_metrics(validation_y, probabilities, classes)
            augmented_models[(layer, float(c_value))] = model
            augmented_candidates.append(
                {"layer": layer, "C": float(c_value), **metrics}
            )
    augmented_choice = min(
        augmented_candidates,
        key=lambda row: (row["log_loss"], row["classwise_ece"], row["layer"], row["C"]),
    )
    baseline_model = baseline_models[float(baseline_choice["C"])]
    augmented_model = augmented_models[
        (str(augmented_choice["layer"]), float(augmented_choice["C"]))
    ]
    selection = {
        "target": target,
        "selection_data": {
            "fit": "discovery_only",
            "tuning": "validation_only",
            "locked_test_used": False,
        },
        "baseline_choice": baseline_choice,
        "representation_choice": augmented_choice,
        "baseline_validation_grid": baseline_candidates,
        "representation_validation_grid": augmented_candidates,
    }
    return selection, baseline_model, augmented_model


def discovery_group_crossfit(
    rows: pd.DataFrame,
    raw_layers: Mapping[str, np.ndarray],
    surface_columns: Sequence[str],
    target: str,
    classes: Sequence[Any],
    selection: Mapping[str, Any],
    seed: int,
    max_folds: int = DISCOVERY_CROSSFIT_MAX_FOLDS,
) -> dict[str, Any]:
    discovery_index = np.flatnonzero(rows["split"].to_numpy() == "discovery")
    discovery_rows = rows.iloc[discovery_index].reset_index(drop=True)
    groups = discovery_rows["world_id"].astype(str).to_numpy()
    folds = min(max_folds, len(np.unique(groups)))
    if folds < 2:
        return {"evaluable": False, "reason": "fewer_than_two_discovery_worlds"}

    baseline_prob = np.zeros((len(discovery_rows), len(classes)), dtype=float)
    augmented_prob = np.zeros_like(baseline_prob)
    selected_layer = str(selection["representation_choice"]["layer"])
    layer_matrix = raw_layers[selected_layer][discovery_index]
    y = discovery_rows[target].to_numpy(dtype=int if target == "H" else str)
    splitter = GroupKFold(n_splits=folds)
    fold_records: list[dict[str, Any]] = []

    for fold_index, (train, heldout) in enumerate(
        splitter.split(discovery_rows, y, groups), start=1
    ):
        if set(np.unique(y[train])) != set(classes):
            return {
                "evaluable": False,
                "reason": "a_crossfit_training_fold_lacks_a_target_class",
                "fold": fold_index,
            }
        preprocessor, _, _ = build_surface_preprocessor(
            discovery_rows.iloc[train], surface_columns
        )
        train_surface = np.asarray(
            preprocessor.fit_transform(discovery_rows.iloc[train][list(surface_columns)]),
            dtype=float,
        )
        heldout_surface = np.asarray(
            preprocessor.transform(discovery_rows.iloc[heldout][list(surface_columns)]),
            dtype=float,
        )
        scaler = StandardScaler().fit(layer_matrix[train])
        train_augmented = np.column_stack(
            [train_surface, scaler.transform(layer_matrix[train])]
        )
        heldout_augmented = np.column_stack(
            [heldout_surface, scaler.transform(layer_matrix[heldout])]
        )
        baseline_model = fit_classifier(
            train_surface,
            y[train],
            float(selection["baseline_choice"]["C"]),
            seed + fold_index,
        )
        augmented_model = fit_classifier(
            train_augmented,
            y[train],
            float(selection["representation_choice"]["C"]),
            seed + fold_index,
        )
        baseline_prob[heldout] = aligned_probabilities(
            baseline_model, heldout_surface, classes
        )
        augmented_prob[heldout] = aligned_probabilities(
            augmented_model, heldout_augmented, classes
        )
        fold_records.append(
            {
                "fold": fold_index,
                "train_worlds": int(len(np.unique(groups[train]))),
                "heldout_worlds": int(len(np.unique(groups[heldout]))),
                "train_rows": int(len(train)),
                "heldout_rows": int(len(heldout)),
            }
        )
    return {
        "evaluable": True,
        "folds": folds,
        "group": "world_id",
        "fold_records": fold_records,
        **evaluate_pair(y, baseline_prob, augmented_prob, classes),
    }


def evaluate_transfer_slices(
    test_rows: pd.DataFrame,
    discovery_rows: pd.DataFrame,
    validation_rows: pd.DataFrame,
    y: np.ndarray,
    baseline_probabilities: np.ndarray,
    augmented_probabilities: np.ndarray,
    classes: Sequence[Any],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for axis in TRANSFER_AXES:
        discovery_values = set(discovery_rows[axis].astype(str))
        validation_values = set(validation_rows[axis].astype(str))
        test_values = set(test_rows[axis].astype(str))
        slices: dict[str, Any] = {}
        for value in sorted(test_values):
            mask = test_rows[axis].astype(str).to_numpy() == value
            slices[value] = {
                "n": int(mask.sum()),
                "classes_present": sorted(str(item) for item in np.unique(y[mask])),
                "novel_vs_discovery": value not in discovery_values,
                "novel_vs_discovery_and_validation": (
                    value not in discovery_values and value not in validation_values
                ),
                **evaluate_pair(
                    y[mask],
                    baseline_probabilities[mask],
                    augmented_probabilities[mask],
                    classes,
                ),
            }
        novel_mask = ~test_rows[axis].astype(str).isin(discovery_values).to_numpy()
        output[axis] = {
            "discovery_values": sorted(discovery_values),
            "validation_values": sorted(validation_values),
            "locked_test_values": sorted(test_values),
            "all_locked_test_values_held_out_from_discovery": bool(
                test_values.isdisjoint(discovery_values)
            ),
            "all_locked_test_values_held_out_from_discovery_and_validation": bool(
                test_values.isdisjoint(discovery_values | validation_values)
            ),
            "slices": slices,
            "heldout_from_discovery_aggregate": (
                {
                    "n": int(novel_mask.sum()),
                    **evaluate_pair(
                        y[novel_mask],
                        baseline_probabilities[novel_mask],
                        augmented_probabilities[novel_mask],
                        classes,
                    ),
                }
                if novel_mask.any()
                else {"n": 0, "evaluable": False}
            ),
        }
    return output


def frequency_bins_from_discovery(
    rows: pd.DataFrame,
    discovery_index: np.ndarray,
    bins: int = SOURCE_FREQUENCY_QUANTILE_BINS,
) -> tuple[np.ndarray, list[float]]:
    values = rows["answer_token_frequency"].to_numpy(dtype=float)
    discovery_values = values[discovery_index]
    quantiles = np.unique(np.quantile(discovery_values, np.linspace(0.0, 1.0, bins + 1)))
    if len(quantiles) < 3:
        return np.zeros(len(rows), dtype=int), quantiles.tolist()
    edges = quantiles[1:-1]
    return np.digitize(values, edges, right=False), quantiles.tolist()


def frequency_matched_control(
    rows: pd.DataFrame,
    test_index: np.ndarray,
    target: str,
    y: np.ndarray,
    baseline_probabilities: np.ndarray,
    augmented_probabilities: np.ndarray,
    classes: Sequence[Any],
) -> dict[str, Any]:
    bin_ids, edges = frequency_bins_from_discovery(
        rows, np.flatnonzero(rows["split"].to_numpy() == "discovery")
    )
    test_bins = bin_ids[test_index]
    selected: list[int] = []
    strata: list[dict[str, Any]] = []
    stimulus = rows.iloc[test_index]["stimulus_id"].astype(str).to_numpy()
    for bin_id in sorted(np.unique(test_bins)):
        per_class = {
            label: np.flatnonzero((test_bins == bin_id) & (y == label))
            for label in classes
        }
        minimum = min(len(index) for index in per_class.values())
        if minimum == 0:
            strata.append(
                {"frequency_bin": int(bin_id), "per_class": 0, "included": False}
            )
            continue
        for label in classes:
            ordered = sorted(
                per_class[label],
                key=lambda index: hashlib.sha256(
                    f"{target}|{stimulus[index]}".encode("utf-8")
                ).hexdigest(),
            )
            selected.extend(ordered[:minimum])
        strata.append(
            {"frequency_bin": int(bin_id), "per_class": int(minimum), "included": True}
        )
    selected_array = np.asarray(sorted(selected), dtype=int)
    if len(selected_array) == 0:
        return {
            "evaluable": False,
            "reason": "no_frequency_bin_contains_every_target_class",
            "quantile_edges": edges,
            "strata": strata,
        }
    return {
        "evaluable": True,
        "matching": "equal_target_class_count_within_discovery_defined_frequency_quantiles",
        "target": target,
        "n": int(len(selected_array)),
        "quantile_edges": edges,
        "strata": strata,
        **evaluate_pair(
            y[selected_array],
            baseline_probabilities[selected_array],
            augmented_probabilities[selected_array],
            classes,
        ),
    }


def jointly_permute_labels_within_world(
    frame: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, int]:
    """Permute the paired (H, W) labels within each world and split."""

    output = frame.copy()
    rng = np.random.default_rng(seed)
    changed = 0
    for _, indices in frame.groupby(["split", "world_id"], sort=True).groups.items():
        index = np.asarray(list(indices), dtype=int)
        if len(index) < 2:
            continue
        permutation = rng.permutation(len(index))
        original = frame.loc[index, ["H", "W"]].to_numpy(dtype=object)
        permuted = original[permutation]
        changed += int(np.any(original != permuted, axis=1).sum())
        output.loc[index, ["H", "W"]] = permuted
    output["H"] = output["H"].astype(int)
    output["W"] = output["W"].astype(str)
    return output, changed


def permutation_control(
    matrices: FeatureMatrices,
    target_classes: Mapping[str, Sequence[Any]],
    observed_improvements: Mapping[str, float],
    c_grid: Sequence[float],
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    null_values = {target: [] for target in TARGETS}
    selected_layers: dict[str, list[str]] = {target: [] for target in TARGETS}
    changed_counts: list[int] = []
    for permutation_index in range(permutations):
        permuted, changed = jointly_permute_labels_within_world(
            matrices.rows, seed + permutation_index + 1
        )
        changed_counts.append(changed)
        # Repeat the complete discovery-fit / validation-selection procedure
        # inside every permutation.  Holding the observed-label layer fixed
        # would omit selection multiplicity and yield an anti-conservative
        # null for the representation-value search.
        permuted_matrices = replace(matrices, rows=permuted)
        for target in TARGETS:
            classes = target_classes[target]
            selection, baseline_model, augmented_model = tune_models(
                permuted_matrices,
                target,
                classes,
                c_grid,
                seed + permutation_index,
            )
            test_y = labels_for(permuted, matrices.indices["locked_test"], target)
            layer = str(selection["representation_choice"]["layer"])
            selected_layers[target].append(layer)
            test_augmented = np.column_stack(
                [matrices.surface["locked_test"], matrices.activations[layer]["locked_test"]]
            )
            baseline_probabilities = aligned_probabilities(
                baseline_model, matrices.surface["locked_test"], classes
            )
            augmented_probabilities = aligned_probabilities(
                augmented_model, test_augmented, classes
            )
            improvement = evaluate_pair(
                test_y,
                baseline_probabilities,
                augmented_probabilities,
                classes,
            )["improvement"]["log_loss"]
            null_values[target].append(float(improvement))

    any_change = any(value > 0 for value in changed_counts)
    result: dict[str, Any] = {
        "evaluable": any_change,
        "permutation_unit": "paired_H_W_labels_within_world_and_split",
        "selection_procedure_repeated_per_permutation": True,
        "permutations": int(permutations),
        "seed": int(seed),
        "changed_rows": {
            "min": int(min(changed_counts)) if changed_counts else 0,
            "max": int(max(changed_counts)) if changed_counts else 0,
            "mean": float(np.mean(changed_counts)) if changed_counts else 0.0,
        },
        "targets": {},
    }
    for target in TARGETS:
        values = null_values[target]
        observed = float(observed_improvements[target])
        result["targets"][target] = {
            "observed_log_loss_improvement": observed,
            "null_mean": float(np.mean(values)),
            "null_ci_low": float(np.quantile(values, 0.025)),
            "null_ci_high": float(np.quantile(values, 0.975)),
            "empirical_one_sided_p": float(
                (1 + sum(value >= observed for value in values)) / (len(values) + 1)
            ),
            "selected_layer_counts": {
                layer: int(selected_layers[target].count(layer))
                for layer in sorted(set(selected_layers[target]))
            },
        }
    if not any_change:
        result["reason"] = "labels_are_constant_within_every_world"
    return result


def target_coordinates(frame: pd.DataFrame, w_classes: Sequence[str]) -> np.ndarray:
    h = frame["H"].to_numpy(dtype=float).reshape(-1, 1)
    w = frame["W"].astype(str).to_numpy()
    one_hot = np.column_stack([(w == label).astype(float) for label in w_classes])
    return np.column_stack([h, one_hot])


def reverse_prediction_diagnostic(
    matrices: FeatureMatrices,
    selected_layers: Iterable[str],
    w_classes: Sequence[str],
    ridge_grid: Sequence[float],
) -> dict[str, Any]:
    coordinates = {
        split: target_coordinates(
            matrices.rows.iloc[matrices.indices[split]], w_classes
        )
        for split in SPLITS
    }
    output: dict[str, Any] = {}
    for layer in sorted(set(selected_layers)):
        candidates: dict[str, list[dict[str, float]]] = {
            "surface": [],
            "surface_plus_source_coordinates": [],
        }
        models: dict[tuple[str, float], Ridge] = {}
        x_by_kind = {
            "surface": matrices.surface,
            "surface_plus_source_coordinates": {
                split: np.column_stack([matrices.surface[split], coordinates[split]])
                for split in SPLITS
            },
        }
        for kind, split_x in x_by_kind.items():
            for alpha in ridge_grid:
                model = Ridge(alpha=float(alpha))
                model.fit(split_x["discovery"], matrices.activations[layer]["discovery"])
                validation_prediction = model.predict(split_x["validation"])
                mse = float(
                    mean_squared_error(
                        matrices.activations[layer]["validation"], validation_prediction
                    )
                )
                candidates[kind].append({"alpha": float(alpha), "validation_mse": mse})
                models[(kind, float(alpha))] = model

        choices = {
            kind: min(values, key=lambda row: (row["validation_mse"], row["alpha"]))
            for kind, values in candidates.items()
        }
        test_stats: dict[str, Any] = {}
        for kind, choice in choices.items():
            model = models[(kind, float(choice["alpha"]))]
            prediction = model.predict(x_by_kind[kind]["locked_test"])
            truth = matrices.activations[layer]["locked_test"]
            test_stats[kind] = {
                "mse": float(mean_squared_error(truth, prediction)),
                "variance_weighted_r2": float(
                    r2_score(truth, prediction, multioutput="variance_weighted")
                ),
            }
        output[layer] = {
            "diagnostic_definition": (
                "Predict the selected standardized activation state from the full "
                "surface baseline, then test whether adding true H and one-hot W "
                "coordinates improves held-out reconstruction. This is diagnostic, "
                "not a causal result."
            ),
            "selection": choices,
            "validation_grid": candidates,
            "locked_test": test_stats,
            "improvement": {
                "mse": float(
                    test_stats["surface"]["mse"]
                    - test_stats["surface_plus_source_coordinates"]["mse"]
                ),
                "variance_weighted_r2": float(
                    test_stats["surface_plus_source_coordinates"]["variance_weighted_r2"]
                    - test_stats["surface"]["variance_weighted_r2"]
                ),
            },
        }
    return output


def load_authorization(path: Path | None) -> tuple[dict[str, Any] | None, list[str]]:
    if path is None:
        return None, []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"authorization_contract_unreadable:{exc}"]
    if not isinstance(payload, dict):
        return None, ["authorization_contract_not_an_object"]
    return payload, []


def validate_authorization(
    authorization: Mapping[str, Any] | None,
    input_paths: Mapping[str, Path],
    surface_columns: Sequence[str],
    c_grid: Sequence[float],
    ridge_grid: Sequence[float],
    permutations: int,
    bootstrap_resamples: int,
    seed: int,
    activation_metadata: Mapping[str, Any],
) -> tuple[bool, list[str], dict[str, Any] | None]:
    reasons: list[str] = []
    if authorization is None:
        return False, ["no_frozen_authorization_contract"], None
    if authorization.get("schema_version") != AUTHORIZATION_SCHEMA:
        reasons.append("authorization_schema_mismatch")
    if authorization.get("status") != "frozen_scoring_authorized":
        reasons.append("authorization_status_not_frozen_scoring_authorized")
    if authorization.get("scoring_authorized") is not True:
        reasons.append("scoring_authorized_is_not_true")
    if authorization.get("claim_eligible") is not True:
        reasons.append("claim_eligible_is_not_true")
    if authorization.get("fixture") is not False:
        reasons.append("authorization_does_not_explicitly_mark_fixture_false")
    if authorization.get("data_class") != "real_fixed_checkpoint_forward_pass":
        reasons.append("authorization_data_class_is_not_real_fixed_checkpoint_forward_pass")
    if authorization.get("selection_frozen_before_locked_test") is not True:
        reasons.append("selection_freeze_not_attested")
    if authorization.get("checkpoint_identity_verified") is not True:
        reasons.append("checkpoint_identity_not_verified")
    analysis_settings = authorization.get("analysis_settings")
    expected_settings = {
        "random_seed": int(seed),
        "calibration_bins": CALIBRATION_BINS,
        "discovery_crossfit_max_folds": DISCOVERY_CROSSFIT_MAX_FOLDS,
        "source_frequency_quantile_bins": SOURCE_FREQUENCY_QUANTILE_BINS,
    }
    if analysis_settings != expected_settings:
        reasons.append("analysis_settings_do_not_match_execution")
    external = authorization.get("external_timestamp")
    if not isinstance(external, dict) or not all(
        isinstance(external.get(key), str) and external.get(key)
        for key in ("kind", "uri", "timestamp_utc")
    ):
        reasons.append("external_timestamp_missing_or_incomplete")

    artifacts = authorization.get("input_artifacts")
    if not isinstance(artifacts, dict):
        reasons.append("input_artifacts_missing")
    else:
        for role, path in input_paths.items():
            record = artifacts.get(role)
            if not isinstance(record, dict):
                reasons.append(f"input_artifact_missing:{role}")
                continue
            if record.get("sha256") != sha256(path):
                reasons.append(f"input_hash_mismatch:{role}")

    authorized_surface = authorization.get("surface_feature_columns")
    if not isinstance(authorized_surface, list) or authorized_surface != list(surface_columns):
        reasons.append("surface_feature_columns_do_not_match_execution")
    authorized_c_grid = authorization.get("regularization_grid")
    try:
        c_grid_matches = isinstance(authorized_c_grid, list) and [
            float(value) for value in authorized_c_grid
        ] == [float(value) for value in c_grid]
    except (TypeError, ValueError):
        c_grid_matches = False
    if not c_grid_matches:
        reasons.append("regularization_grid_does_not_match_execution")
    authorized_ridge_grid = authorization.get("ridge_grid")
    try:
        ridge_grid_matches = isinstance(authorized_ridge_grid, list) and [
            float(value) for value in authorized_ridge_grid
        ] == [float(value) for value in ridge_grid]
    except (TypeError, ValueError):
        ridge_grid_matches = False
    if not ridge_grid_matches:
        reasons.append("ridge_grid_does_not_match_execution")
    raw_required_axes = authorization.get("required_transfer_axes")
    required_axes = set(raw_required_axes) if isinstance(raw_required_axes, list) else set()
    if required_axes != set(TRANSFER_AXES):
        reasons.append("required_transfer_axes_must_be_lexicon_template_rewrite")

    thresholds = authorization.get("thresholds")
    required_thresholds = {
        "heldout_log_loss_improvement_lcb_min",
        "calibration_improvement_lcb_min",
        "permutation_alpha",
        "reverse_r2_improvement_min",
        "transfer_log_loss_improvement_min",
        "frequency_matched_log_loss_improvement_min",
        "min_locked_test_rows",
        "min_locked_test_worlds",
        "min_rows_per_target_class",
        "min_permutations",
        "min_bootstrap_resamples",
    }
    if not isinstance(thresholds, dict):
        reasons.append("thresholds_missing")
        thresholds = None
    else:
        missing = sorted(key for key in required_thresholds if thresholds.get(key) is None)
        if missing:
            reasons.append(f"thresholds_incomplete:{','.join(missing)}")
        effect_thresholds = (
            "heldout_log_loss_improvement_lcb_min",
            "calibration_improvement_lcb_min",
            "reverse_r2_improvement_min",
            "transfer_log_loss_improvement_min",
            "frequency_matched_log_loss_improvement_min",
        )
        for key in effect_thresholds:
            value = thresholds.get(key)
            try:
                valid = value is not None and math.isfinite(float(value)) and float(value) >= 0.0
            except (TypeError, ValueError):
                valid = False
            if not valid:
                reasons.append(f"threshold_must_be_finite_nonnegative:{key}")
        alpha = thresholds.get("permutation_alpha")
        try:
            alpha_valid = alpha is not None and 0.0 < float(alpha) < 1.0
        except (TypeError, ValueError):
            alpha_valid = False
        if not alpha_valid:
            reasons.append("permutation_alpha_out_of_range")
        min_permutations = thresholds.get("min_permutations")
        try:
            if min_permutations is None or int(min_permutations) < 99:
                reasons.append("frozen_min_permutations_below_99")
            if min_permutations is None or int(min_permutations) > permutations:
                reasons.append("execution_has_fewer_than_frozen_min_permutations")
        except (TypeError, ValueError):
            reasons.append("min_permutations_is_not_an_integer")
        min_bootstrap = thresholds.get("min_bootstrap_resamples")
        try:
            if min_bootstrap is None or int(min_bootstrap) < 200:
                reasons.append("frozen_min_bootstrap_resamples_below_200")
            if min_bootstrap is None or int(min_bootstrap) > bootstrap_resamples:
                reasons.append("execution_has_fewer_than_frozen_min_bootstrap_resamples")
        except (TypeError, ValueError):
            reasons.append("min_bootstrap_resamples_is_not_an_integer")
        for key, lower_bound in (
            ("min_locked_test_rows", 1),
            ("min_locked_test_worlds", 2),
            ("min_rows_per_target_class", 2),
        ):
            value = thresholds.get(key)
            try:
                valid = value is not None and int(value) >= lower_bound
            except (TypeError, ValueError):
                valid = False
            if not valid:
                reasons.append(f"invalid_minimum:{key}")

    if activation_metadata.get("fixture") is not False:
        reasons.append("activation_metadata_does_not_explicitly_mark_fixture_false")
    if activation_metadata.get("data_class") != "real_fixed_checkpoint_forward_pass":
        reasons.append("activation_metadata_data_class_not_real_fixed_checkpoint_forward_pass")
    if activation_metadata.get("extraction_position") != "final_query_token_before_any_candidate_continuation":
        reasons.append("activation_extraction_position_mismatch")
    return len(reasons) == 0, reasons, thresholds


def build_gate_checks(
    authorized: bool,
    authorization_reasons: Sequence[str],
    thresholds: Mapping[str, Any] | None,
    input_audit: Mapping[str, Any],
    target_results: Mapping[str, Mapping[str, Any]],
    transfer_results: Mapping[str, Mapping[str, Any]],
    permutation: Mapping[str, Any],
    reverse: Mapping[str, Any],
    frequency_controls: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "authorization": {
            "pass": authorized,
            "reasons": list(authorization_reasons),
        }
    }
    if not authorized or thresholds is None:
        checks["thresholded_scientific_checks"] = {
            "pass": False,
            "reason": "authorization_or_frozen_thresholds_unavailable",
        }
        return checks

    locked_counts = input_audit["class_counts"]["locked_test"]
    rows_pass = locked_counts["rows"] >= int(thresholds["min_locked_test_rows"])
    worlds = int(target_results["H"]["locked_test_worlds"])
    worlds_pass = worlds >= int(thresholds["min_locked_test_worlds"])
    class_count_pass = all(
        min(int(value) for value in locked_counts[target].values())
        >= int(thresholds["min_rows_per_target_class"])
        for target in TARGETS
    )
    checks["sample_size"] = {
        "pass": rows_pass and worlds_pass and class_count_pass,
        "locked_test_rows": locked_counts["rows"],
        "locked_test_worlds": worlds,
        "minimum_class_counts": {
            target: min(int(value) for value in locked_counts[target].values())
            for target in TARGETS
        },
    }

    for target in TARGETS:
        bootstrap = target_results[target]["locked_test_cluster_bootstrap"]
        log_lcb = bootstrap["metrics"]["log_loss"]["ci_low"]
        calibration_lcb = bootstrap["metrics"]["classwise_ece"]["ci_low"]
        checks[f"{target}_locked_test_value"] = {
            "pass": bool(
                log_lcb >= float(thresholds["heldout_log_loss_improvement_lcb_min"])
                and calibration_lcb >= float(thresholds["calibration_improvement_lcb_min"])
            ),
            "log_loss_improvement_lcb": log_lcb,
            "calibration_improvement_lcb": calibration_lcb,
        }

        transfer_checks: dict[str, bool] = {}
        expected_classes = {
            str(value) for value in target_results[target]["classes"]
        }
        for axis in TRANSFER_AXES:
            axis_result = transfer_results[target][axis]
            aggregate = axis_result["heldout_from_discovery_aggregate"]
            slice_checks = [
                set(slice_result["classes_present"]) == expected_classes
                and slice_result["improvement"]["log_loss"]
                >= float(thresholds["transfer_log_loss_improvement_min"])
                for slice_result in axis_result["slices"].values()
            ]
            transfer_checks[axis] = bool(
                axis_result[
                    "all_locked_test_values_held_out_from_discovery_and_validation"
                ]
                and aggregate.get("n", 0) > 0
                and aggregate["improvement"]["log_loss"]
                >= float(thresholds["transfer_log_loss_improvement_min"])
                and slice_checks
                and all(slice_checks)
            )
        checks[f"{target}_transfer"] = {
            "pass": all(transfer_checks.values()),
            "axes": transfer_checks,
        }

        frequency = frequency_controls[target]
        checks[f"{target}_source_frequency_matching"] = {
            "pass": bool(
                frequency.get("evaluable")
                and frequency["improvement"]["log_loss"]
                >= float(thresholds["frequency_matched_log_loss_improvement_min"])
            ),
            "evaluable": frequency.get("evaluable", False),
        }

        permutation_target = permutation["targets"][target]
        checks[f"{target}_within_world_permutation"] = {
            "pass": bool(
                permutation.get("evaluable")
                and permutation_target["empirical_one_sided_p"]
                <= float(thresholds["permutation_alpha"])
            ),
            "empirical_one_sided_p": permutation_target["empirical_one_sided_p"],
        }

    reverse_values = [
        result["improvement"]["variance_weighted_r2"] for result in reverse.values()
    ]
    checks["reverse_prediction"] = {
        "pass": bool(
            reverse_values
            and min(reverse_values) >= float(thresholds["reverse_r2_improvement_min"])
        ),
        "minimum_selected_layer_r2_improvement": min(reverse_values) if reverse_values else None,
    }
    checks["thresholded_scientific_checks"] = {
        "pass": all(
            item.get("pass") is True
            for key, item in checks.items()
            if key not in {"authorization", "thresholded_scientific_checks"}
        )
    }
    return checks


def analyze_gate_a(
    manifest_path: Path,
    activations_path: Path,
    features_path: Path,
    authorization_path: Path | None,
    *,
    c_grid: Sequence[float],
    ridge_grid: Sequence[float],
    permutations: int,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
    if permutations < 1 or bootstrap_resamples < 1:
        raise InputValidationError("permutations and bootstrap_resamples must be positive")
    manifest = load_table(manifest_path)
    features = load_table(features_path)
    activation_ids, raw_layers, activation_metadata = load_activation_npz(
        activations_path
    )
    authorization, authorization_load_reasons = load_authorization(authorization_path)
    surface_columns = list(
        authorization.get("surface_feature_columns", DEFAULT_SURFACE_COLUMNS)
        if authorization is not None
        else DEFAULT_SURFACE_COLUMNS
    )
    if not set(DEFAULT_SURFACE_COLUMNS).issubset(surface_columns):
        missing = sorted(set(DEFAULT_SURFACE_COLUMNS) - set(surface_columns))
        raise InputValidationError(
            f"surface baseline omits required behavioral/surface columns: {missing}"
        )
    if len(surface_columns) != len(set(surface_columns)):
        raise InputValidationError("surface feature columns must be unique")
    if set(surface_columns) & {"H", "W", "split", "stimulus_id", "world_id"}:
        raise InputValidationError("surface baseline contains target, split, or identifier leakage")

    rows, aligned_layers, input_audit = validate_and_align_inputs(
        manifest, features, activation_ids, raw_layers, surface_columns
    )
    matrices = prepare_feature_matrices(rows, aligned_layers, surface_columns)
    input_paths = {
        "sample_manifest": manifest_path,
        "activation_npz": activations_path,
        "behavioral_surface_features": features_path,
    }
    authorized, authorization_reasons, thresholds = validate_authorization(
        authorization,
        input_paths,
        surface_columns,
        c_grid,
        ridge_grid,
        permutations,
        bootstrap_resamples,
        seed,
        activation_metadata,
    )
    authorization_reasons = authorization_load_reasons + authorization_reasons
    authorized = authorized and not authorization_load_reasons

    classes_by_target: dict[str, list[Any]] = {
        "H": [0, 1],
        "W": list(input_audit["w_classes"]),
    }
    selections: dict[str, dict[str, Any]] = {}
    fitted: dict[str, tuple[LogisticRegression, LogisticRegression]] = {}
    for target in TARGETS:
        selection, baseline_model, augmented_model = tune_models(
            matrices, target, classes_by_target[target], c_grid, seed
        )
        selections[target] = selection
        fitted[target] = (baseline_model, augmented_model)

    frozen_selection = {
        "schema_version": SCHEMA_VERSION,
        "surface_feature_columns": surface_columns,
        "regularization_grid": [float(value) for value in c_grid],
        "targets": selections,
    }
    selection_sha = canonical_sha256(frozen_selection)

    # This is the first point at which locked-test H/W values are inspected.
    # The hyperparameters and layer choices above are already immutable under
    # ``selection_sha``.
    rows, input_audit = open_locked_test_labels(
        rows,
        classes_by_target["W"],
        selection_sha,
        input_audit,
    )
    matrices = replace(matrices, rows=rows)

    target_results: dict[str, Any] = {}
    transfer_results: dict[str, Any] = {}
    frequency_controls: dict[str, Any] = {}
    observed_improvements: dict[str, float] = {}
    test_index = matrices.indices["locked_test"]
    test_rows = rows.iloc[test_index].reset_index(drop=True)
    discovery_rows = rows.iloc[matrices.indices["discovery"]].reset_index(drop=True)
    validation_rows = rows.iloc[matrices.indices["validation"]].reset_index(drop=True)
    test_worlds = test_rows["world_id"].astype(str).to_numpy()

    for target in TARGETS:
        classes = classes_by_target[target]
        selection = selections[target]
        baseline_model, augmented_model = fitted[target]
        layer = str(selection["representation_choice"]["layer"])
        test_augmented = np.column_stack(
            [matrices.surface["locked_test"], matrices.activations[layer]["locked_test"]]
        )
        test_y = labels_for(rows, test_index, target)
        baseline_probabilities = aligned_probabilities(
            baseline_model, matrices.surface["locked_test"], classes
        )
        augmented_probabilities = aligned_probabilities(
            augmented_model, test_augmented, classes
        )
        locked_evaluation = evaluate_pair(
            test_y, baseline_probabilities, augmented_probabilities, classes
        )
        observed_improvements[target] = float(
            locked_evaluation["improvement"]["log_loss"]
        )
        bootstrap = cluster_bootstrap_improvement(
            test_y,
            test_worlds,
            baseline_probabilities,
            augmented_probabilities,
            classes,
            bootstrap_resamples,
            seed + (1000 if target == "W" else 0),
        )
        crossfit = discovery_group_crossfit(
            rows,
            aligned_layers,
            surface_columns,
            target,
            classes,
            selection,
            seed,
        )
        target_results[target] = {
            "target_type": "binary" if target == "H" else "exact_multinomial",
            "classes": [json_scalar(value) for value in classes],
            "selection_sha256": selection_sha,
            "selected_layer": layer,
            "discovery_group_crossfit": crossfit,
            "locked_test_worlds": int(test_rows["world_id"].nunique()),
            "locked_test": locked_evaluation,
            "locked_test_cluster_bootstrap": bootstrap,
        }
        transfer_results[target] = evaluate_transfer_slices(
            test_rows,
            discovery_rows,
            validation_rows,
            test_y,
            baseline_probabilities,
            augmented_probabilities,
            classes,
        )
        frequency_controls[target] = frequency_matched_control(
            rows,
            test_index,
            target,
            test_y,
            baseline_probabilities,
            augmented_probabilities,
            classes,
        )

    reverse = reverse_prediction_diagnostic(
        matrices,
        [
            str(selections[target]["representation_choice"]["layer"])
            for target in TARGETS
        ],
        classes_by_target["W"],
        ridge_grid,
    )
    permutation = permutation_control(
        matrices,
        classes_by_target,
        observed_improvements,
        c_grid,
        permutations,
        seed + 10000,
    )
    checks = build_gate_checks(
        authorized,
        authorization_reasons,
        thresholds,
        input_audit,
        target_results,
        transfer_results,
        permutation,
        reverse,
        frequency_controls,
    )
    thresholded_pass = checks.get("thresholded_scientific_checks", {}).get("pass") is True
    gate_pass = bool(authorized and thresholded_pass)

    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "acl2027_gate_a_representation_value_analysis",
        "evidence_class": (
            "real_fixed_checkpoint_gate_evidence" if authorized else "analysis_only_unauthorized"
        ),
        "claim_eligible": bool(authorized),
        "fixed_checkpoint_training": {
            "pretraining": False,
            "continued_pretraining": False,
            "fine_tuning": False,
            "lora": False,
            "weight_editing": False,
            "optimizer_steps": False,
        },
        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "execution": {
            "seed": int(seed),
            "permutations": int(permutations),
            "bootstrap_resamples": int(bootstrap_resamples),
            "regularization_grid": [float(value) for value in c_grid],
            "ridge_grid": [float(value) for value in ridge_grid],
            "calibration_bins": CALIBRATION_BINS,
            "discovery_crossfit_max_folds": DISCOVERY_CROSSFIT_MAX_FOLDS,
            "source_frequency_quantile_bins": SOURCE_FREQUENCY_QUANTILE_BINS,
        },
        "inputs": {
            role: {"path": str(path), "sha256": sha256(path)}
            for role, path in input_paths.items()
        }
        | (
            {
                "authorization_contract": {
                    "path": str(authorization_path),
                    "sha256": sha256(authorization_path),
                }
            }
            if authorization_path is not None and authorization_path.is_file()
            else {}
        ),
        "authorization": {
            "authorized": authorized,
            "reasons": authorization_reasons,
            "thresholds": thresholds,
        },
        "input_audit": input_audit,
        "activation_metadata": activation_metadata,
        "selection_freeze": {
            "sha256": selection_sha,
            "record": frozen_selection,
            "locked_test_used_for_selection": False,
        },
        "target_results": target_results,
        "transfer_slices": transfer_results,
        "source_frequency_matched_controls": frequency_controls,
        "reverse_prediction": reverse,
        "within_world_label_permutation": permutation,
        "gate_checks": checks,
        "verdict": {
            "gate": "A_representation_value",
            "scientific_gate_pass": gate_pass,
            "status": (
                "pass"
                if gate_pass
                else (
                    "empirical_threshold_failure"
                    if authorized
                    else "fail_closed_unauthorized_or_fixture"
                )
            ),
            "allowed_claim": (
                "Pre-output states add locked-test representation value under the frozen Gate-A contract."
                if gate_pass
                else "No Gate-A representation-value claim is licensed."
            ),
            "forbidden_claims": [
                "a probe identifies an internal mechanism",
                "geometry alone establishes source arbitration",
                "fixture, mock, smoke, or unauthorized inputs pass Gate A",
                "a pretraining-origin claim",
            ],
        },
    }


def fail_closed_error_report(exc: Exception) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "acl2027_gate_a_representation_value_analysis",
        "claim_eligible": False,
        "verdict": {
            "gate": "A_representation_value",
            "scientific_gate_pass": False,
            "status": "input_validation_failed",
            "allowed_claim": "No Gate-A representation-value claim is licensed.",
        },
        "error": {"type": type(exc).__name__, "message": str(exc)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-manifest", required=True, type=Path)
    parser.add_argument("--activations", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--c-grid", default="0.01,0.1,1,10")
    parser.add_argument("--ridge-grid", default="0.01,0.1,1,10,100")
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--bootstrap-resamples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261120)
    args = parser.parse_args()

    print(
        "Evaluating whether frozen pre-output activations add locked-test H/W "
        "prediction beyond the complete behavioral/surface baseline."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = analyze_gate_a(
            args.sample_manifest,
            args.activations,
            args.features,
            args.authorization,
            c_grid=parse_grid(args.c_grid),
            ridge_grid=parse_grid(args.ridge_grid),
            permutations=args.permutations,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        exit_code = 0
    except (InputValidationError, OSError, json.JSONDecodeError, ValueError) as exc:
        result = fail_closed_error_report(exc)
        exit_code = 2
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, default=json_scalar) + "\n",
        encoding="utf-8",
    )
    print(
        f"Gate A pass: {result['verdict']['scientific_gate_pass']} "
        f"({result['verdict']['status']})"
    )
    print(f"Wrote {args.output}")
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
