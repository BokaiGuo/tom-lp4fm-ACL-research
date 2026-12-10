#!/usr/bin/env python3
"""Read-only analysis of ACL 2027 discovery interface diagnostics.

The analyzer consumes already-completed exploratory interface-diagnostic
JSONL runs.  It does not import or load a model, tokenizer, or training stack.
Each run is kept separate (important because the 2-world Llama smoke is a
subset of the 12-world smoke), and every result remains explicitly
claim-ineligible with a null scientific-gate verdict.

For both complete-sequence sum log probability and mean token log probability
the output contains:

* per-arm P/F/H/W/V summaries;
* row-paired raw-vs-chat and newline-vs-no-terminator contrasts;
* per-world paired effects and deterministic world-cluster bootstrap CIs;
* sum-vs-mean winner flips and their relation to token-length imbalance;
* candidate-token length imbalance rates; and
* deterministic generation mapping coverage and category distributions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = "acl2027_discovery_interface_diagnostic_analysis_v1"
BUILD_ID = "acl2027_discovery_interface_diagnostic_analysis_20261120"
SOURCE_SCHEMA_VERSION = "acl2027_discovery_interface_diagnostic_run_v1"
EVIDENCE_CLASS = "real_data_exploratory_interface_smoke"
CANDIDATE_ROLES = (
    "queried_belief",
    "reality",
    "other_agent",
    "object_distractor",
)
INTERFACES = ("raw_causal", "official_chat_template")
TERMINATIONS = ("no_terminator", "newline_terminator")
ARMS = tuple(
    f"{interface}__{termination}"
    for interface in INTERFACES
    for termination in TERMINATIONS
)
SCORE_BASES = {
    "sum_logprob": "candidate_sequence_logprob_sum",
    "mean_token_logprob": "candidate_sequence_logprob_mean",
}
MAPPING_POLICIES = (
    "strict_full_exact",
    "first_nonempty_line_exact",
    "prefix_boundary",
    "unique_candidate_mention",
)
CONTRASTS = {
    "raw_vs_chat__no_terminator": (
        "raw_causal__no_terminator",
        "official_chat_template__no_terminator",
    ),
    "raw_vs_chat__newline_terminator": (
        "raw_causal__newline_terminator",
        "official_chat_template__newline_terminator",
    ),
    "newline_vs_no_terminator__raw_causal": (
        "raw_causal__no_terminator",
        "raw_causal__newline_terminator",
    ),
    "newline_vs_no_terminator__official_chat_template": (
        "official_chat_template__no_terminator",
        "official_chat_template__newline_terminator",
    ),
}
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261120
FLOAT_TOLERANCE = 1e-6


class AnalysisValidationError(ValueError):
    """Raised when a source run violates its frozen exploratory contract."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise AnalysisValidationError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            rows.append(value)
    return rows


def _finite(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AnalysisValidationError(f"{label} is not numeric") from exc
    if not math.isfinite(result):
        raise AnalysisValidationError(f"{label} is not finite")
    return result


def _close(left: float, right: float, tolerance: float = FLOAT_TOLERANCE) -> bool:
    return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        raise AnalysisValidationError("Cannot take the mean of an empty collection")
    return float(sum(materialized) / len(materialized))


def compute_estimands(scores: Mapping[str, Any]) -> dict[str, Any]:
    if set(scores) != set(CANDIDATE_ROLES):
        raise AnalysisValidationError("Candidate score roles changed")
    values = {role: _finite(scores[role], f"score.{role}") for role in CANDIDATE_ROLES}
    belief = values["queried_belief"]
    reality = values["reality"]
    competitors = {role: value for role, value in values.items() if role != "queried_belief"}
    maximum = max(values.values())
    winners = [role for role in CANDIDATE_ROLES if values[role] == maximum]
    winner = winners[0] if len(winners) == 1 else "TIE"
    p_value = int(belief > reality)
    f_value = int(belief > max(competitors.values()))
    return {
        "P": p_value,
        "F": f_value,
        "H": p_value * (1 - f_value),
        "W": winner,
        "V": max(competitors.values()) - belief,
    }


def _validate_mapping(mapping: Mapping[str, Any], label: str) -> None:
    if set(mapping) != set(MAPPING_POLICIES) | {"normalized_text"}:
        raise AnalysisValidationError(f"{label}: generation mapping policies changed")
    for policy in MAPPING_POLICIES:
        record = mapping[policy]
        if not isinstance(record, Mapping):
            raise AnalysisValidationError(f"{label}.{policy} is not an object")
        status = record.get("status")
        role = record.get("role")
        matched = record.get("matched_roles")
        if status not in {"mapped", "unmapped", "ambiguous"}:
            raise AnalysisValidationError(f"{label}.{policy}: invalid status")
        if not isinstance(matched, list) or any(
            candidate not in CANDIDATE_ROLES for candidate in matched
        ):
            raise AnalysisValidationError(f"{label}.{policy}: invalid matched roles")
        if status == "mapped":
            if role not in CANDIDATE_ROLES or matched != [role]:
                raise AnalysisValidationError(f"{label}.{policy}: invalid mapped role")
        elif role is not None:
            raise AnalysisValidationError(f"{label}.{policy}: non-mapped role is non-null")


def _validate_arm(arm_name: str, arm: Mapping[str, Any], row_label: str) -> None:
    interface, termination = arm_name.split("__", maxsplit=1)
    if arm.get("interface") != interface or arm.get("termination") != termination:
        raise AnalysisValidationError(f"{row_label}/{arm_name}: arm labels disagree")
    counts = arm.get("candidate_token_counts")
    token_ids = arm.get("candidate_token_ids")
    token_logprobs = arm.get("candidate_token_logprobs")
    sum_scores = arm.get("candidate_sequence_logprob_sum")
    mean_scores = arm.get("candidate_sequence_logprob_mean")
    for value, label in (
        (counts, "candidate_token_counts"),
        (token_ids, "candidate_token_ids"),
        (token_logprobs, "candidate_token_logprobs"),
        (sum_scores, "candidate_sequence_logprob_sum"),
        (mean_scores, "candidate_sequence_logprob_mean"),
    ):
        if not isinstance(value, Mapping) or set(value) != set(CANDIDATE_ROLES):
            raise AnalysisValidationError(f"{row_label}/{arm_name}: {label} roles changed")
    for role in CANDIDATE_ROLES:
        count = counts[role]
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise AnalysisValidationError(
                f"{row_label}/{arm_name}/{role}: invalid token count"
            )
        if not isinstance(token_ids[role], list) or len(token_ids[role]) != count:
            raise AnalysisValidationError(
                f"{row_label}/{arm_name}/{role}: token ids/count mismatch"
            )
        if not isinstance(token_logprobs[role], list) or len(token_logprobs[role]) != count:
            raise AnalysisValidationError(
                f"{row_label}/{arm_name}/{role}: token logprobs/count mismatch"
            )
        pieces = [
            _finite(value, f"{row_label}/{arm_name}/{role}.token_logprob")
            for value in token_logprobs[role]
        ]
        observed_sum = _finite(sum_scores[role], f"{row_label}/{arm_name}/{role}.sum")
        observed_mean = _finite(mean_scores[role], f"{row_label}/{arm_name}/{role}.mean")
        if not _close(observed_sum, sum(pieces)):
            raise AnalysisValidationError(
                f"{row_label}/{arm_name}/{role}: sum score disagrees with token pieces"
            )
        if not _close(observed_mean, observed_sum / count):
            raise AnalysisValidationError(
                f"{row_label}/{arm_name}/{role}: mean score disagrees with sum/count"
            )
    recomputed = compute_estimands(sum_scores)
    for key in ("P", "F", "H", "W"):
        if arm.get(key) != recomputed[key]:
            raise AnalysisValidationError(
                f"{row_label}/{arm_name}: stored sum-logprob {key} changed"
            )
    if not _close(_finite(arm.get("V"), f"{row_label}/{arm_name}.V"), recomputed["V"]):
        raise AnalysisValidationError(
            f"{row_label}/{arm_name}: stored sum-logprob V changed"
        )


def validate_run(
    manifest_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SOURCE_SCHEMA_VERSION:
        raise AnalysisValidationError(f"{manifest_path}: source schema changed")
    frozen_manifest_values = {
        "status": "complete_exploratory_smoke",
        "mode": "engineering_smoke",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "evidence_class": EVIDENCE_CLASS,
        "fixture": False,
        "gate_evaluation_performed": False,
        "target_model_training_performed": False,
        "parameter_update_count": 0,
        "optimizer_steps": 0,
        "selected_split": "discovery",
    }
    for key, expected in frozen_manifest_values.items():
        if manifest.get(key) != expected:
            raise AnalysisValidationError(
                f"{manifest_path}: exploratory safety field {key} changed"
            )
    if manifest.get("pre_run_weight_fingerprint") != manifest.get(
        "post_run_weight_fingerprint"
    ):
        raise AnalysisValidationError(f"{manifest_path}: weight fingerprint changed")
    generation = manifest.get("generation", {})
    if generation != {"do_sample": False, "max_new_tokens": 16, "num_beams": 1}:
        raise AnalysisValidationError(f"{manifest_path}: generation policy changed")

    artifact = manifest.get("artifact", {})
    run_dir = manifest_path.parent.resolve()
    artifact_path = (run_dir / str(artifact.get("path", ""))).resolve()
    if not artifact_path.is_relative_to(run_dir) or not artifact_path.is_file():
        raise AnalysisValidationError(f"{manifest_path}: artifact path is invalid")
    if sha256(artifact_path) != artifact.get("sha256"):
        raise AnalysisValidationError(f"{manifest_path}: artifact SHA-256 mismatch")
    rows = read_jsonl(artifact_path)
    if len(rows) != manifest.get("row_count") or len(rows) != artifact.get("rows"):
        raise AnalysisValidationError(f"{manifest_path}: row count mismatch")
    model = manifest.get("model", {})
    analysis_id = str(model.get("analysis_id", ""))
    if not analysis_id:
        raise AnalysisValidationError(f"{manifest_path}: model analysis id missing")

    cell_ids: set[str] = set()
    by_world_runs: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        label = str(row.get("cell_id", "missing-cell"))
        frozen_row_values = {
            "claim_eligible": False,
            "scientific_gate_verdict": None,
            "evidence_class": EVIDENCE_CLASS,
            "fixture": False,
            "gate_evaluation_performed": False,
            "parameter_update_count": 0,
            "split": "discovery",
            "model_analysis_id": analysis_id,
        }
        for key, expected in frozen_row_values.items():
            if row.get(key) != expected:
                raise AnalysisValidationError(f"{label}: safety field {key} changed")
        if label in cell_ids:
            raise AnalysisValidationError(f"{label}: duplicate cell id")
        cell_ids.add(label)
        world_id = str(row.get("world_id", ""))
        run = row.get("fractional_run")
        if not world_id or not isinstance(run, int):
            raise AnalysisValidationError(f"{label}: invalid world/fractional run")
        by_world_runs[world_id].add(run)
        candidates = row.get("candidate_answers")
        if not isinstance(candidates, Mapping) or set(candidates) != set(CANDIDATE_ROLES):
            raise AnalysisValidationError(f"{label}: candidate roles changed")
        scoring_arms = row.get("scoring_arms")
        if not isinstance(scoring_arms, Mapping) or set(scoring_arms) != set(ARMS):
            raise AnalysisValidationError(f"{label}: scoring arms changed")
        for arm_name in ARMS:
            _validate_arm(arm_name, scoring_arms[arm_name], label)
        generations = row.get("generations")
        if not isinstance(generations, Mapping) or set(generations) != set(INTERFACES):
            raise AnalysisValidationError(f"{label}: generation interfaces changed")
        for interface in INTERFACES:
            record = generations[interface]
            if record.get("interface") != interface:
                raise AnalysisValidationError(f"{label}: generation interface disagrees")
            _validate_mapping(record.get("mapping", {}), f"{label}/{interface}")

    if any(runs != set(range(1, 9)) for runs in by_world_runs.values()):
        raise AnalysisValidationError(
            f"{manifest_path}: every world must contain all eight fractional runs"
        )
    selected_worlds = list(manifest.get("selected_world_ids", []))
    if sorted(by_world_runs) != selected_worlds or selected_worlds != sorted(selected_worlds):
        raise AnalysisValidationError(f"{manifest_path}: selected world ids changed")
    return manifest, rows, artifact_path


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise AnalysisValidationError("Cannot take quantile of empty values")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def _derived_seed(*labels: str) -> int:
    payload = "|".join([str(BOOTSTRAP_SEED), *labels])
    return int(hashlib.sha256(payload.encode()).hexdigest()[:16], 16)


def world_cluster_bootstrap(
    world_values: Mapping[str, float], *, seed: int, draws: int = BOOTSTRAP_DRAWS
) -> dict[str, Any]:
    if draws < 1:
        raise AnalysisValidationError("Bootstrap draws must be positive")
    worlds = sorted(world_values)
    if not worlds:
        raise AnalysisValidationError("World-cluster bootstrap has no worlds")
    observed = mean(world_values[world] for world in worlds)
    rng = random.Random(seed)
    replicates = sorted(
        mean(world_values[worlds[rng.randrange(len(worlds))]] for _ in worlds)
        for _ in range(draws)
    )
    return {
        "estimate": observed,
        "ci95_low": _quantile(replicates, 0.025),
        "ci95_high": _quantile(replicates, 0.975),
        "confidence_level": 0.95,
        "method": "percentile_world_cluster_bootstrap",
        "cluster_unit": "world_id",
        "clusters": len(worlds),
        "draws": draws,
        "seed": seed,
    }


def _scores(row: Mapping[str, Any], arm: str, basis: str) -> Mapping[str, float]:
    return row["scoring_arms"][arm][SCORE_BASES[basis]]


def summarize_arm(
    rows: Sequence[Mapping[str, Any]], arm: str, basis: str
) -> dict[str, Any]:
    values = [compute_estimands(_scores(row, arm, basis)) for row in rows]
    winner_counts = Counter(str(value["W"]) for value in values)
    v_values = [float(value["V"]) for value in values]
    return {
        "rows": len(rows),
        "worlds": len({str(row["world_id"]) for row in rows}),
        "P": {
            "count": sum(value["P"] for value in values),
            "rate": mean(value["P"] for value in values),
        },
        "F": {
            "count": sum(value["F"] for value in values),
            "rate": mean(value["F"] for value in values),
        },
        "H": {
            "count": sum(value["H"] for value in values),
            "rate": mean(value["H"] for value in values),
        },
        "W": {
            "counts": dict(sorted(winner_counts.items())),
            "rates": {
                winner: count / len(values)
                for winner, count in sorted(winner_counts.items())
            },
        },
        "V": {
            "mean": mean(v_values),
            "median": float(statistics.median(v_values)),
            "minimum": min(v_values),
            "maximum": max(v_values),
        },
    }


def paired_contrast(
    rows: Sequence[Mapping[str, Any]],
    left_arm: str,
    right_arm: str,
    basis: str,
    *,
    run_id: str,
    contrast_name: str,
) -> dict[str, Any]:
    by_world: dict[str, list[dict[str, float]]] = defaultdict(list)
    transitions: Counter[str] = Counter()
    for row in rows:
        left = compute_estimands(_scores(row, left_arm, basis))
        right = compute_estimands(_scores(row, right_arm, basis))
        effect = {
            metric: float(right[metric]) - float(left[metric])
            for metric in ("P", "F", "H", "V")
        }
        effect["winner_changed"] = float(left["W"] != right["W"])
        by_world[str(row["world_id"])].append(effect)
        transitions[f"{left['W']}->{right['W']}"] += 1

    world_effects: list[dict[str, Any]] = []
    metric_world_values: dict[str, dict[str, float]] = {
        metric: {} for metric in ("P", "F", "H", "V", "winner_changed")
    }
    for world_id in sorted(by_world):
        effects = by_world[world_id]
        estimates = {
            metric: mean(effect[metric] for effect in effects)
            for metric in metric_world_values
        }
        for metric, value in estimates.items():
            metric_world_values[metric][world_id] = value
        world_effects.append(
            {"world_id": world_id, "paired_rows": len(effects), **estimates}
        )

    inference: dict[str, Any] = {}
    for metric, world_values in metric_world_values.items():
        summary = world_cluster_bootstrap(
            world_values,
            seed=_derived_seed(run_id, basis, contrast_name, metric),
        )
        summary["unit"] = (
            "rate_difference" if metric in {"P", "F", "H"} else
            "winner_change_rate" if metric == "winner_changed" else
            f"{basis}_units"
        )
        if metric in {"P", "F", "H", "winner_changed"}:
            summary["estimate_percentage_points"] = 100 * summary["estimate"]
            summary["ci95_low_percentage_points"] = 100 * summary["ci95_low"]
            summary["ci95_high_percentage_points"] = 100 * summary["ci95_high"]
        inference[metric] = summary
    return {
        "direction": "right_minus_left",
        "left_arm": left_arm,
        "right_arm": right_arm,
        "paired_rows": len(rows),
        "paired_worlds": len(by_world),
        "winner_transition_counts": dict(sorted(transitions.items())),
        "world_effects": world_effects,
        "world_cluster_bootstrap_95ci": inference,
    }


def token_length_summary(
    rows: Sequence[Mapping[str, Any]], arm: str
) -> dict[str, Any]:
    patterns: Counter[str] = Counter()
    unequal_worlds: set[str] = set()
    unequal = 0
    for row in rows:
        counts = row["scoring_arms"][arm]["candidate_token_counts"]
        pattern = ",".join(str(counts[role]) for role in CANDIDATE_ROLES)
        patterns[pattern] += 1
        if len(set(counts.values())) != 1:
            unequal += 1
            unequal_worlds.add(str(row["world_id"]))
    return {
        "candidate_role_order": list(CANDIDATE_ROLES),
        "rows": len(rows),
        "rows_with_unequal_candidate_token_lengths": unequal,
        "unequal_row_rate": unequal / len(rows),
        "worlds_with_any_unequal_row": len(unequal_worlds),
        "token_count_pattern_counts": dict(sorted(patterns.items())),
    }


def sum_vs_mean_summary(
    rows: Sequence[Mapping[str, Any]], arm: str
) -> dict[str, Any]:
    transitions: Counter[str] = Counter()
    by_world: dict[str, list[int]] = defaultdict(list)
    by_length_balance = {
        "equal_candidate_lengths": {"rows": 0, "winner_flips": 0},
        "unequal_candidate_lengths": {"rows": 0, "winner_flips": 0},
    }
    estimand_disagreements = Counter()
    for row in rows:
        sum_estimands = compute_estimands(_scores(row, arm, "sum_logprob"))
        mean_estimands = compute_estimands(_scores(row, arm, "mean_token_logprob"))
        flipped = int(sum_estimands["W"] != mean_estimands["W"])
        transitions[f"{sum_estimands['W']}->{mean_estimands['W']}"] += 1
        by_world[str(row["world_id"])].append(flipped)
        counts = row["scoring_arms"][arm]["candidate_token_counts"]
        group = (
            "equal_candidate_lengths"
            if len(set(counts.values())) == 1
            else "unequal_candidate_lengths"
        )
        by_length_balance[group]["rows"] += 1
        by_length_balance[group]["winner_flips"] += flipped
        for metric in ("P", "F", "H"):
            estimand_disagreements[metric] += int(
                sum_estimands[metric] != mean_estimands[metric]
            )
        if group == "equal_candidate_lengths" and flipped:
            raise AnalysisValidationError(
                "Sum/mean winner changed despite equal candidate token lengths"
            )
    for record in by_length_balance.values():
        record["winner_flip_rate"] = (
            record["winner_flips"] / record["rows"] if record["rows"] else None
        )
    flips = sum(sum(values) for values in by_world.values())
    return {
        "rows": len(rows),
        "winner_flip_count": flips,
        "winner_flip_rate": flips / len(rows),
        "winner_transition_counts": dict(sorted(transitions.items())),
        "P_F_H_disagreement_counts": {
            key: estimand_disagreements[key] for key in ("P", "F", "H")
        },
        "by_candidate_length_balance": by_length_balance,
        "per_world": [
            {
                "world_id": world_id,
                "rows": len(by_world[world_id]),
                "winner_flip_count": sum(by_world[world_id]),
                "winner_flip_rate": mean(by_world[world_id]),
            }
            for world_id in sorted(by_world)
        ],
    }


def generation_summary(
    rows: Sequence[Mapping[str, Any]], interface: str
) -> dict[str, Any]:
    policy_summaries: dict[str, Any] = {}
    for policy in MAPPING_POLICIES:
        statuses: Counter[str] = Counter()
        roles: Counter[str] = Counter()
        categories: Counter[str] = Counter()
        for row in rows:
            result = row["generations"][interface]["mapping"][policy]
            status = str(result["status"])
            statuses[status] += 1
            if status == "mapped":
                role = str(result["role"])
                roles[role] += 1
                categories[f"mapped:{role}"] += 1
            else:
                categories[status] += 1
        mapped = statuses["mapped"]
        policy_summaries[policy] = {
            "rows": len(rows),
            "mapped": mapped,
            "coverage": mapped / len(rows),
            "status_counts": dict(sorted(statuses.items())),
            "status_rates": {
                key: value / len(rows) for key, value in sorted(statuses.items())
            },
            "mapped_role_counts": dict(sorted(roles.items())),
            "mapped_role_distribution_conditional_on_mapped": {
                key: value / mapped for key, value in sorted(roles.items())
            } if mapped else {},
            "outcome_category_counts": dict(sorted(categories.items())),
            "outcome_category_rates": {
                key: value / len(rows) for key, value in sorted(categories.items())
            },
        }
    stop_reasons = Counter(
        str(row["generations"][interface]["stop_reason"]) for row in rows
    )
    max_exhausted = sum(
        bool(row["generations"][interface]["max_new_tokens_exhausted"])
        for row in rows
    )
    return {
        "rows": len(rows),
        "stop_reason_counts": dict(sorted(stop_reasons.items())),
        "max_new_tokens_exhausted_count": max_exhausted,
        "max_new_tokens_exhausted_rate": max_exhausted / len(rows),
        "mapping_policies": policy_summaries,
    }


def analyze_run(
    run_id: str,
    manifest_path: Path,
    manifest: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    artifact_path: Path,
    repo: Path,
) -> dict[str, Any]:
    scoring = {
        basis: {arm: summarize_arm(rows, arm, basis) for arm in ARMS}
        for basis in SCORE_BASES
    }
    contrasts = {
        basis: {
            name: paired_contrast(
                rows,
                left,
                right,
                basis,
                run_id=run_id,
                contrast_name=name,
            )
            for name, (left, right) in CONTRASTS.items()
        }
        for basis in SCORE_BASES
    }
    return {
        "run_id": run_id,
        "source": {
            "manifest_path": str(manifest_path.relative_to(repo)),
            "manifest_sha256": sha256(manifest_path),
            "artifact_path": str(artifact_path.relative_to(repo)),
            "artifact_sha256": sha256(artifact_path),
        },
        "model": dict(manifest["model"]),
        "sample": {
            "split": "discovery",
            "rows": len(rows),
            "worlds": len({str(row["world_id"]) for row in rows}),
            "world_ids": sorted({str(row["world_id"]) for row in rows}),
            "factorial_rows_per_world": 8,
        },
        "source_safety": {
            "claim_eligible": False,
            "scientific_gate_verdict": None,
            "evidence_class": EVIDENCE_CLASS,
            "training_performed": False,
            "parameter_update_count": 0,
            "weight_fingerprint_unchanged": True,
        },
        "scoring_estimands": scoring,
        "paired_interface_contrasts": contrasts,
        "candidate_token_length": {
            arm: token_length_summary(rows, arm) for arm in ARMS
        },
        "sum_vs_mean_winner_flips": {
            arm: sum_vs_mean_summary(rows, arm) for arm in ARMS
        },
        "generation_mapping": {
            interface: generation_summary(rows, interface)
            for interface in INTERFACES
        },
    }


def resolve_manifests(repo: Path, requested: Sequence[Path]) -> list[Path]:
    if requested:
        raw_paths = list(requested)
    else:
        raw_paths = sorted(
            path.parent
            for path in (repo / "results" / "acl2027").glob(
                "interface_smoke_*/manifest.json"
            )
        )
    manifests: list[Path] = []
    for raw in raw_paths:
        path = raw if raw.is_absolute() else repo / raw
        if path.is_dir():
            path = path / "manifest.json"
        elif path.name != "manifest.json":
            candidate = path.parent / "manifest.json"
            if path.suffix == ".jsonl" and candidate.is_file():
                path = candidate
        path = path.resolve()
        if not path.is_file():
            raise AnalysisValidationError(f"Missing interface manifest: {path}")
        manifests.append(path)
    if not manifests:
        raise AnalysisValidationError("No interface diagnostic runs were found")
    if len(manifests) != len(set(manifests)):
        raise AnalysisValidationError("Duplicate interface diagnostic run requested")
    return manifests


def build_analysis(repo: Path, requested: Sequence[Path]) -> dict[str, Any]:
    manifests = resolve_manifests(repo, requested)
    analyses: dict[str, Any] = {}
    model_run_index: dict[str, list[str]] = defaultdict(list)
    for manifest_path in manifests:
        manifest, rows, artifact_path = validate_run(manifest_path)
        run_id = manifest_path.parent.name
        if run_id in analyses:
            raise AnalysisValidationError(f"Duplicate run id: {run_id}")
        print(
            f"Analyzing {run_id}: {len(rows)} frozen exploratory rows; no model execution.",
            flush=True,
        )
        analyses[run_id] = analyze_run(
            run_id,
            manifest_path,
            manifest,
            rows,
            artifact_path,
            repo,
        )
        model_run_index[str(manifest["model"]["analysis_id"])].append(run_id)
    return {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_type": "read_only_exploratory_interface_diagnostic_analysis",
        "artifact_status": "exploratory_nonclaim_analysis",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "gate_evaluation_performed": False,
        "read_only_source_analysis": True,
        "model_loading_performed": False,
        "model_inference_performed": False,
        "tokenizer_loading_performed": False,
        "training_performed": False,
        "parameter_updates_performed": False,
        "corpus_modified": False,
        "design_modified": False,
        "contracts_modified": False,
        "registry_modified": False,
        "statistical_contract": {
            "independent_cluster": "world_id",
            "paired_unit": "cell_id within world",
            "bootstrap": "deterministic percentile world-cluster bootstrap",
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_base_seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
            "contrast_direction": "right_minus_left",
            "runs_pooled": False,
            "reason_runs_not_pooled": (
                "Runs may overlap in worlds (the current Llama 2-world smoke is a "
                "subset of the 12-world smoke) and are therefore analyzed separately."
            ),
        },
        "model_run_index": {
            model: sorted(run_ids) for model, run_ids in sorted(model_run_index.items())
        },
        "runs": analyses,
        "interpretation_boundary": (
            "All estimates and bootstrap intervals are descriptive diagnostics of "
            "explicitly exploratory discovery-smoke runs. They are not confirmatory "
            "intervals, do not evaluate a scientific gate, and cannot license a paper "
            "claim or a held-out conclusion."
        ),
    }


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    repo_default = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=repo_default)
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        default=[],
        help="Run directory, manifest.json, or interface_diagnostic.jsonl; repeatable",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/acl2027/discovery_interface_diagnostic_analysis_20261120/"
            "analysis.json"
        ),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output if args.output.is_absolute() else repo / args.output
    payload = build_analysis(repo, args.run)
    atomic_write_json(output, payload)
    print(
        json.dumps(
            {
                "claim_eligible": False,
                "scientific_gate_verdict": None,
                "runs": list(payload["runs"]),
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
