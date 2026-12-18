#!/usr/bin/env python3
"""Fit on FANToM and evaluate, without refitting, on locked OpenToM generations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_DATASET = "FANToM-v1"
TEST_DATASET = "OpenToM"
ERROR_ROLES = {"reality", "other_source"}
MAPPED_ROLES = (
    "abstention", "ambiguous", "different", "generic_plausible",
    "other_source", "queried_belief", "reality",
)
NUMERIC = (
    "audit_vulnerability", "pairwise_margin", "rewrite_sensitivity",
    "candidate_frequency", "answer_token_length", "hidden_failure",
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "pairwise_margin": ("pairwise_margin",),
    "candidate_frequency": ("candidate_frequency",),
    "answer_length": ("answer_token_length",),
    "audit_without_provenance": (
        "audit_vulnerability", "pairwise_margin", "rewrite_sensitivity",
        "candidate_frequency", "answer_token_length", "hidden_failure",
    ),
    "full_audit": (
        "audit_vulnerability", "pairwise_margin", "rewrite_sensitivity",
        "candidate_frequency", "answer_token_length", "hidden_failure",
        "runner_up_provenance",
    ),
}
BASELINES = ("pairwise_margin", "candidate_frequency", "answer_length", "majority_source")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False,
                        dtype={field: str for field in ("dataset", "model_id", "item_id", "cluster_id")})
    required = {
        "item_id", "dataset", "model_id", "cluster_id", "pairwise_correct",
        "hidden_failure", "audit_vulnerability", "pairwise_margin",
        "runner_up_provenance", "rewrite_sensitivity", "candidate_frequency",
        "answer_token_length", "generation_mapped", "generation_role",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if frame.duplicated(["dataset", "model_id", "item_id"]).any():
        raise ValueError("item_id must be unique within dataset and model")
    for field in (*NUMERIC, "pairwise_correct", "generation_mapped"):
        frame[field] = pd.to_numeric(frame[field], errors="raise")
        if not np.isfinite(frame[field]).all():
            raise ValueError(f"Nonfinite prediction input: {field}")
    for field in ("pairwise_correct", "hidden_failure", "generation_mapped"):
        if not frame[field].isin([0, 1]).all():
            raise ValueError(f"Nonbinary prediction input: {field}")
    expected_hidden = (frame["pairwise_correct"] == 1) & (frame["audit_vulnerability"] >= 0)
    if not (frame["hidden_failure"] == expected_hidden).all():
        raise ValueError("Hidden-failure label disagrees with the frozen strict comparison")
    observed_roles = set(frame.loc[frame["generation_mapped"] == 1, "generation_role"])
    unexpected = observed_roles - set(MAPPED_ROLES)
    if unexpected:
        raise ValueError(f"unexpected mapped generation roles: {sorted(unexpected)}")
    if not frame.loc[frame["generation_mapped"] == 0, "generation_role"].isin(
        ["unresolved", "unresolvable"]
    ).all():
        raise ValueError("Unmapped generation has a resolved role")
    frame["generation_error"] = frame["generation_role"].isin(ERROR_ROLES).astype(int)
    return frame


def make_pipeline(features: tuple[str, ...]) -> Pipeline:
    numeric = [feature for feature in features if feature != "runner_up_provenance"]
    categorical = [feature for feature in features if feature == "runner_up_provenance"]
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", StandardScaler(), numeric))
    if categorical:
        transformers.append(("provenance", OneHotEncoder(handle_unknown="ignore"), categorical))
    return Pipeline([
        ("features", ColumnTransformer(transformers, remainder="drop")),
        ("model", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=20261008)),
    ])


def safe_auc(y: np.ndarray, probability: np.ndarray) -> float:
    return float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else math.nan


def calibration_slope(y: np.ndarray, probability: np.ndarray) -> float:
    if len(np.unique(y)) != 2:
        return math.nan
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000, random_state=20261008)
    model.fit(logit, y)
    return float(model.coef_[0, 0])


def risk_difference(frame: pd.DataFrame) -> float:
    selected = frame[(frame["pairwise_correct"] == 1) & (frame["generation_mapped"] == 1)]
    positive = selected[selected["hidden_failure"] == 1]["generation_error"]
    negative = selected[selected["hidden_failure"] == 0]["generation_error"]
    if positive.empty or negative.empty:
        return math.nan
    return float(positive.mean() - negative.mean())


def binary_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "brier": float(brier_score_loss(y, probability)),
        "auroc": safe_auc(y, probability),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
    }


def _summary(draws: list[float], estimate: float, n_clusters: int) -> dict[str, Any]:
    values = np.asarray(draws, dtype=float)
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(values, 0.025)) if values.size else math.nan,
        "ci_high": float(np.quantile(values, 0.975)) if values.size else math.nan,
        "n_bootstrap_valid": int(values.size),
        "n_clusters": n_clusters,
    }


def bootstrap_test(
    test: pd.DataFrame,
    probabilities: dict[str, np.ndarray],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    """Cluster bootstrap with coverage on all rows and scores on mapped rows only."""
    test = test.reset_index(drop=True)
    clusters = sorted(test["cluster_id"].astype(str).unique())
    positions = {
        cluster: np.flatnonzero(test["cluster_id"].astype(str).to_numpy() == cluster)
        for cluster in clusters
    }
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    calibration_stride = max(1, resamples // 1000)
    for bootstrap_index in range(resamples):
        sampled_clusters = rng.choice(clusters, size=len(clusters), replace=True)
        indices = np.concatenate([positions[cluster] for cluster in sampled_clusters])
        sample = test.iloc[indices].copy().reset_index(drop=True)
        rd = risk_difference(sample)
        if math.isfinite(rd):
            draws["risk_difference"].append(rd)
        draws["mapping_coverage"].append(float(sample["generation_mapped"].mean()))
        mapped_mask = sample["generation_mapped"].to_numpy(dtype=int) == 1
        if not mapped_mask.any():
            continue
        y = sample.loc[mapped_mask, "generation_error"].to_numpy(dtype=int)
        for name, all_probability in probabilities.items():
            probability = all_probability[indices][mapped_mask]
            metrics = binary_metrics(y, probability)
            for metric, value in metrics.items():
                if math.isfinite(value):
                    draws[f"{name}.{metric}"].append(value)
        for baseline in BASELINES:
            full = binary_metrics(y, probabilities["full_audit"][indices][mapped_mask])
            base = binary_metrics(y, probabilities[baseline][indices][mapped_mask])
            for metric in ("brier", "log_loss"):
                draws[f"improvement.{baseline}.{metric}"].append(base[metric] - full[metric])
            if math.isfinite(full["auroc"]) and math.isfinite(base["auroc"]):
                draws[f"improvement.{baseline}.auroc"].append(full["auroc"] - base["auroc"])
        if bootstrap_index % calibration_stride == 0:
            slope = calibration_slope(y, probabilities["full_audit"][indices][mapped_mask])
            if math.isfinite(slope):
                draws["full_audit.calibration_slope"].append(slope)

    mapped = test[test["generation_mapped"] == 1]
    if mapped.empty:
        raise ValueError("locked test contains no mapped generations")
    y = mapped["generation_error"].to_numpy(dtype=int)
    mapped_indices = mapped.index.to_numpy(dtype=int)
    observed: dict[str, Any] = {
        "risk_difference": _summary(draws["risk_difference"], risk_difference(test), len(clusters)),
        "mapping_coverage": _summary(
            draws["mapping_coverage"], float(test["generation_mapped"].mean()), len(clusters)
        ),
        "n_mapped": int(len(mapped)),
        "n_unresolved": int(len(test) - len(mapped)),
        "n_mapped_hidden_failures": int(
            ((mapped["pairwise_correct"] == 1) & (mapped["hidden_failure"] == 1)).sum()
        ),
        "predictors": {},
        "full_audit_improvement_over_baselines": {},
    }
    observed_metrics: dict[str, dict[str, float]] = {}
    for name, all_probability in probabilities.items():
        metrics = binary_metrics(y, all_probability[mapped_indices])
        observed_metrics[name] = metrics
        report = {f"{metric}_estimate": value for metric, value in metrics.items()}
        for metric, value in metrics.items():
            report[metric] = _summary(draws[f"{name}.{metric}"], value, len(clusters))
        if name == "full_audit":
            report["calibration_slope"] = _summary(
                draws["full_audit.calibration_slope"],
                calibration_slope(y, all_probability[mapped_indices]),
                len(clusters),
            )
        observed["predictors"][name] = report
    full_metrics = observed_metrics["full_audit"]
    for baseline in BASELINES:
        base = observed_metrics[baseline]
        improvement = {
            "brier": base["brier"] - full_metrics["brier"],
            "auroc": full_metrics["auroc"] - base["auroc"],
            "log_loss": base["log_loss"] - full_metrics["log_loss"],
        }
        observed["full_audit_improvement_over_baselines"][baseline] = {
            metric: _summary(
                draws[f"improvement.{baseline}.{metric}"], value, len(clusters)
            )
            for metric, value in improvement.items()
        }
    return observed


def fitted_parameters(pipeline: Pipeline) -> dict[str, Any]:
    model = pipeline.named_steps["model"]
    transformer = pipeline.named_steps["features"]
    return {
        "feature_names": list(transformer.get_feature_names_out()),
        "classes": model.classes_.tolist(),
        "intercept": model.intercept_.tolist(),
        "coefficients": model.coef_.tolist(),
    }


def aligned_source_probabilities(pipeline: Pipeline, frame: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    raw = pipeline.predict_proba(frame[list(features)])
    classes = list(pipeline.named_steps["model"].classes_)
    aligned = np.full((len(frame), len(MAPPED_ROLES)), 1e-12, dtype=float)
    for index, role in enumerate(classes):
        aligned[:, MAPPED_ROLES.index(role)] = raw[:, index]
    aligned /= aligned.sum(axis=1, keepdims=True)
    return aligned


def source_class_report(
    train: pd.DataFrame, test: pd.DataFrame, seed: int, resamples: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    mapped_train = train[train["generation_mapped"] == 1]
    mapped_test = test[test["generation_mapped"] == 1].reset_index(drop=True)
    if mapped_test.empty or len(set(mapped_train["generation_role"])) < 2:
        return {}, {}
    reports: dict[str, Any] = {}
    fits: dict[str, Any] = {}
    probabilities: dict[str, np.ndarray] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, features in {
        "candidate_frequency": FEATURE_SETS["candidate_frequency"],
        "full_audit": FEATURE_SETS["full_audit"],
    }.items():
        pipeline = make_pipeline(features)
        pipeline.fit(mapped_train[list(features)], mapped_train["generation_role"])
        probabilities[name] = aligned_source_probabilities(pipeline, mapped_test, features)
        predictions[name] = np.asarray(MAPPED_ROLES)[probabilities[name].argmax(axis=1)]
        y = mapped_test["generation_role"].to_numpy()
        reports[name] = {
            "accuracy": float(accuracy_score(y, predictions[name])),
            "log_loss": float(log_loss(y, probabilities[name], labels=list(MAPPED_ROLES))),
            "labels": list(MAPPED_ROLES),
            "confusion_matrix": confusion_matrix(y, predictions[name], labels=list(MAPPED_ROLES)).tolist(),
        }
        fits[name] = fitted_parameters(pipeline)
    clusters = sorted(mapped_test["cluster_id"].astype(str).unique())
    positions = {
        cluster: np.flatnonzero(mapped_test["cluster_id"].astype(str).to_numpy() == cluster)
        for cluster in clusters
    }
    rng = np.random.default_rng(seed)
    accuracy_gain: list[float] = []
    log_loss_gain: list[float] = []
    y = mapped_test["generation_role"].to_numpy()
    for _ in range(resamples):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = np.concatenate([positions[cluster] for cluster in sampled])
        accuracy_gain.append(
            float(accuracy_score(y[indices], predictions["full_audit"][indices]))
            - float(accuracy_score(y[indices], predictions["candidate_frequency"][indices]))
        )
        log_loss_gain.append(
            float(log_loss(y[indices], probabilities["candidate_frequency"][indices], labels=list(MAPPED_ROLES)))
            - float(log_loss(y[indices], probabilities["full_audit"][indices], labels=list(MAPPED_ROLES)))
        )
    reports["full_minus_candidate_frequency"] = {
        "accuracy_gain": _summary(
            accuracy_gain,
            reports["full_audit"]["accuracy"] - reports["candidate_frequency"]["accuracy"],
            len(clusters),
        ),
        "log_loss_improvement": _summary(
            log_loss_gain,
            reports["candidate_frequency"]["log_loss"] - reports["full_audit"]["log_loss"],
            len(clusters),
        ),
    }
    return reports, fits


def analyze_model(frame: pd.DataFrame, model_id: str, seed: int, resamples: int) -> dict[str, Any]:
    model_frame = frame[frame["model_id"] == model_id].copy()
    train = model_frame[model_frame["dataset"] == TRAIN_DATASET].copy()
    test = model_frame[model_frame["dataset"] == TEST_DATASET].copy().reset_index(drop=True)
    mapped_train = train[train["generation_mapped"] == 1]
    if train.empty or test.empty:
        raise ValueError(f"{model_id}: missing frozen train or test dataset")
    if len(np.unique(mapped_train["generation_error"])) != 2:
        raise ValueError(f"{model_id}: mapped training outcome has only one class")
    probabilities: dict[str, np.ndarray] = {}
    fits: dict[str, Any] = {}
    majority_probability = float(mapped_train["generation_error"].mean())
    probabilities["majority_source"] = np.full(len(test), majority_probability)
    fits["majority_source"] = {"training_error_rate": majority_probability}
    for name, features in FEATURE_SETS.items():
        pipeline = make_pipeline(features)
        pipeline.fit(mapped_train[list(features)], mapped_train["generation_error"])
        probabilities[name] = pipeline.predict_proba(test[list(features)])[:, 1]
        fits[name] = fitted_parameters(pipeline)
    summary = bootstrap_test(test, probabilities, seed, resamples)
    source_prediction, source_fits = source_class_report(train, test, seed + 701, resamples)
    full = summary["predictors"]["full_audit"]
    pairwise = summary["predictors"]["pairwise_margin"]
    source_comparison = source_prediction.get("full_minus_candidate_frequency", {})
    enough_hidden = summary["n_mapped_hidden_failures"] >= 20
    gates = {
        "at_least_20_mapped_hidden_failure_test_items": enough_hidden,
        "mapping_coverage_at_least_0_90": summary["mapping_coverage"]["estimate"] >= 0.90,
        "risk_difference_ci_low_above_0_05": summary["risk_difference"]["ci_low"] > 0.05,
        "full_audit_calibration_slope_positive": full["calibration_slope"]["estimate"] > 0,
        "full_audit_brier_better_than_pairwise": full["brier_estimate"] < pairwise["brier_estimate"],
        "full_audit_auroc_better_than_pairwise": full["auroc_estimate"] > pairwise["auroc_estimate"],
        "full_audit_log_loss_better_than_all_simple_baselines": all(
            full["log_loss_estimate"] < summary["predictors"][name]["log_loss_estimate"]
            for name in BASELINES
        ),
        "source_class_accuracy_better_than_candidate_frequency": bool(
            source_comparison
            and source_comparison["accuracy_gain"]["estimate"] > 0
            and source_comparison["log_loss_improvement"]["estimate"] > 0
        ),
    }
    return {
        "model_id": model_id,
        "n_train_items": len(train),
        "n_mapped_train_items": len(mapped_train),
        "n_test_items": len(test),
        "n_train_clusters": int(train["cluster_id"].nunique()),
        "n_test_clusters": int(test["cluster_id"].nunique()),
        "frozen_fit": fits,
        "frozen_source_class_fit": source_fits,
        "locked_test": summary,
        "locked_source_class_prediction": source_prediction,
        "gates": gates,
        "cross_dataset_prediction_gate_pass": all(gates.values()),
        "conditional_status": "adequately_populated" if enough_hidden else "underpowered_inconclusive_by_preregistration",
    }


def validate_registry(path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    decision = json.loads(path.read_text(encoding="utf-8"))
    if decision.get("decision") != "cross_dataset_option_free_registry_frozen_pre_generation":
        raise ValueError("dataset-role registry is not frozen")
    registry_path = path.parent / "cluster_registry.csv"
    if not registry_path.is_file() or sha256(registry_path) != decision["registry_sha256"]:
        raise ValueError("cluster registry hash does not match its frozen decision")
    registry = pd.read_csv(registry_path, keep_default_na=False, dtype=str)
    if registry.duplicated(["dataset", "construction_id"]).any():
        raise ValueError("Duplicate construction IDs in frozen registry")
    allowed_items = set(registry[["dataset", "construction_id", "cluster_id"]]
                        .itertuples(index=False, name=None))
    observed_items = set(frame[["dataset", "item_id", "cluster_id"]]
                         .itertuples(index=False, name=None))
    if not observed_items <= allowed_items:
        raise ValueError("Prediction table contains an item or cluster outside the frozen registry")
    for _, rows in frame.groupby("model_id", sort=False):
        if set(rows[["dataset", "item_id", "cluster_id"]].itertuples(index=False, name=None)) != observed_items:
            raise ValueError("Frozen panel models must share the adjudicated item set")
    return {
        "path": str(path), "sha256": sha256(path),
        "registry_path": str(registry_path), "registry_sha256": decision["registry_sha256"],
        "n_frozen_clusters": len({(dataset, cluster) for dataset, _, cluster in allowed_items}),
        "n_observed_clusters": len({(dataset, cluster) for dataset, _, cluster in observed_items}),
    }


def validate_panel(path: Path, observed_models: set[str]) -> dict[str, Any]:
    panel = json.loads(path.read_text(encoding="utf-8"))
    if panel.get("decision") != "candidate_set_model_panel_frozen" or panel.get("scoring_authorized") is not True:
        raise PermissionError("four-model panel is not fully resolved and scoring-authorized")
    expected = {entry["analysis_id"] for entry in panel["models"]}
    if observed_models != expected:
        raise ValueError(f"prediction models differ from frozen panel: expected={sorted(expected)}, observed={sorted(observed_models)}")
    return {"path": str(path), "sha256": sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--table-decision", required=True, type=Path)
    parser.add_argument("--registry-decision", required=True)
    parser.add_argument("--panel-registry", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    source = Path(args.input)
    table_decision = json.loads(args.table_decision.read_text(encoding="utf-8"))
    source_hash = sha256(source)
    if (table_decision.get("decision") != "cross_dataset_option_free_prediction_table_frozen"
        or table_decision.get("output_sha256") != source_hash):
        raise ValueError("Prediction table differs from its frozen assembly decision")
    frame = read_rows(source)
    if table_decision.get("n_rows") != len(frame):
        raise ValueError("Prediction table row count differs from its assembly decision")
    if set(frame["dataset"]) != {TRAIN_DATASET, TEST_DATASET}:
        raise ValueError("dataset roles differ from frozen FANToM/OpenToM registry")
    registry_record = validate_registry(Path(args.registry_decision), frame)
    panel_record = validate_panel(Path(args.panel_registry), set(frame["model_id"]))
    models = [
        analyze_model(frame, model_id, args.seed + index * 10000, args.bootstrap_resamples)
        for index, model_id in enumerate(sorted(frame["model_id"].unique()))
    ]
    complete = len(models) == 4 and all(model["cross_dataset_prediction_gate_pass"] for model in models)
    output = {
        "decision": "cross_dataset_option_free_prediction_pass" if complete else "cross_dataset_option_free_prediction_fail_or_inconclusive",
        "input": {"path": str(source), "sha256": source_hash,
                  "table_decision_sha256": sha256(args.table_decision)},
        "dataset_registry": registry_record,
        "model_panel": panel_record,
        "dataset_A": TRAIN_DATASET,
        "dataset_B": TEST_DATASET,
        "bootstrap_resamples": args.bootstrap_resamples,
        "independent_sampling_unit": "conversation_or_story_cluster_id",
        "frozen_feature_sets": FEATURE_SETS,
        "models": models,
        "all_four_preregistered_models_pass": complete,
        "open_tom_refitting_performed": False,
        "allowed_now": "Promote cross-dataset predictive validity only if all four preregistered models pass every conjunctive gate.",
        "forbidden_now": "Do not refit, reselect features, change aliases, or tune thresholds on OpenToM.",
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": output["decision"], "n_models": len(models)}, indent=2))


if __name__ == "__main__":
    main()
