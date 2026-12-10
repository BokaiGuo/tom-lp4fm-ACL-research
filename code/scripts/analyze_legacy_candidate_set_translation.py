#!/usr/bin/env python3
"""Translate legacy complete-candidate scores into V, H, and composition metrics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROLE_ORDER = ("queried_belief", "reality", "other_agent", "object_distractor")
STAGE44_CONTRASTS = (
    ("description_order", "role_first", "state_first"),
    ("negation_evidential_wording", "affirmative_direct", "negated_exclusion"),
    ("negation_evidential_wording", "affirmative_direct", "source_explicit"),
    ("coreference_pronoun_ambiguity", "name_explicit", "pronoun_resolved"),
    ("coreference_pronoun_ambiguity", "name_explicit", "pronoun_ambiguous"),
    ("role_label_vs_name", "name_explicit", "role_label"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def bootstrap_mean_ci(
    values: list[float], *, seed: int, resamples: int
) -> tuple[float, float, float]:
    if not values:
        raise ValueError("cannot bootstrap an empty vector")
    rng = random.Random(seed)
    n = len(values)
    draws = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)]
    return sum(values) / n, percentile(draws, 0.025), percentile(draws, 0.975)


def parse_scores(row: dict[str, str]) -> dict[str, float]:
    raw = json.loads(row["candidate_logprobs_json"])
    if set(raw) != set(ROLE_ORDER):
        raise ValueError(f"{row['stimulus_id']}: unexpected candidate roles {sorted(raw)}")
    scores = {role: float(raw[role]) for role in ROLE_ORDER}
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"{row['stimulus_id']}: non-finite candidate score")
    return scores


def row_metrics(row: dict[str, str]) -> dict[str, Any]:
    scores = parse_scores(row)
    belief = scores["queried_belief"]
    rivals = {role: score for role, score in scores.items() if role != "queried_belief"}
    max_rival = max(rivals.values())
    max_all = max(scores.values())
    winners = [role for role in ROLE_ORDER if scores[role] == max_all]
    pairwise = int(belief > scores["reality"])
    fullset = int(belief > max_rival)
    return {
        "query_belief_vulnerability": max_rival - belief,
        "query_belief_over_reality": pairwise,
        "query_belief_fullset_top1": fullset,
        "pairwise_preserved_fullset_displaced": pairwise * (1 - fullset),
        "winner_provenance": winners[0] if len(winners) == 1 else "tie:" + "+".join(winners),
    }


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = []
    for row in rows:
        enriched: dict[str, Any] = dict(row)
        enriched.update(row_metrics(row))
        output.append(enriched)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty output: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stage44_analysis(
    rows: list[dict[str, Any]], *, seed: int, resamples: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_parent_axis_arm: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["parent_stimulus_id"], row["linguistic_axis"], row["linguistic_arm"])
        if key in by_parent_axis_arm:
            raise ValueError(f"duplicate Stage44 cell: {key}")
        by_parent_axis_arm[key] = row
    contrast_rows: list[dict[str, Any]] = []
    winner_rows: list[dict[str, Any]] = []
    for contrast_index, (axis, reference, treatment) in enumerate(STAGE44_CONTRASTS):
        parents = sorted(
            {
                parent
                for parent, row_axis, arm in by_parent_axis_arm
                if row_axis == axis and arm == reference
            }
        )
        paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for parent in parents:
            left = by_parent_axis_arm.get((parent, axis, reference))
            right = by_parent_axis_arm.get((parent, axis, treatment))
            if left is None or right is None:
                raise ValueError(f"incomplete Stage44 contrast: {parent}, {axis}")
            paired.append((left, right))
        delta_v = [
            right["query_belief_vulnerability"] - left["query_belief_vulnerability"]
            for left, right in paired
        ]
        estimate, ci_low, ci_high = bootstrap_mean_ci(
            delta_v, seed=seed + contrast_index, resamples=resamples
        )
        contrast_name = f"{treatment}_minus_{reference}"
        contrast_rows.append(
            {
                "linguistic_axis": axis,
                "contrast": contrast_name,
                "n_parent_groups": len(paired),
                "mean_delta_v": estimate,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "reference_displacement_rate": sum(
                    left["pairwise_preserved_fullset_displaced"] for left, _ in paired
                )
                / len(paired),
                "treatment_displacement_rate": sum(
                    right["pairwise_preserved_fullset_displaced"] for _, right in paired
                )
                / len(paired),
                "displacement_rate_difference": sum(
                    right["pairwise_preserved_fullset_displaced"]
                    - left["pairwise_preserved_fullset_displaced"]
                    for left, right in paired
                )
                / len(paired),
                "direction": (
                    "vulnerability_increase" if ci_low > 0 else "vulnerability_decrease" if ci_high < 0 else "unresolved"
                ),
            }
        )
        for arm_name, selected in ((reference, [x[0] for x in paired]), (treatment, [x[1] for x in paired])):
            counts = Counter(row["winner_provenance"] for row in selected)
            for winner in sorted(counts):
                winner_rows.append(
                    {
                        "linguistic_axis": axis,
                        "contrast": contrast_name,
                        "arm": arm_name,
                        "winner_provenance": winner,
                        "count": counts[winner],
                        "proportion": counts[winner] / len(selected),
                        "n_parent_groups": len(selected),
                    }
                )
    return contrast_rows, winner_rows


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        raise ValueError("cannot average empty values")
    return sum(materialized) / len(materialized)


def stage52_analysis(
    rows: list[dict[str, Any]], *, seed: int, resamples: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    keys = (
        "crossed_item_id",
        "pressure_type",
        "context_target_tokens",
        "linguistic_arm",
        "stage52_story_form",
    )
    cells: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(str(row[field]) for field in keys)
        if key in cells:
            raise ValueError(f"duplicate Stage52 cell: {key}")
        cells[key] = row
    worlds = sorted({str(row["crossed_item_id"]) for row in rows})
    by_predicate_world: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    detail: list[dict[str, Any]] = []
    for world in worlds:
        for pressure in sorted({str(row["pressure_type"]) for row in rows}):
            for length in sorted({str(row["context_target_tokens"]) for row in rows}):
                for arm in sorted({str(row["linguistic_arm"]) for row in rows}):
                    common = (world, pressure, length, arm)
                    base = cells.get((*common, "active_unembedded"))
                    passive = cells.get((*common, "passive_unembedded"))
                    if base is None or passive is None:
                        raise ValueError(f"missing Stage52 primitive cell: {common}")
                    for predicate in ("reportative", "factive"):
                        local = cells.get((*common, f"local_{predicate}"))
                        compound = cells.get((*common, f"passive_local_{predicate}"))
                        if local is None or compound is None:
                            raise ValueError(f"missing Stage52 compound cell: {common}, {predicate}")
                        rho_v = (
                            compound["query_belief_vulnerability"]
                            - passive["query_belief_vulnerability"]
                            - local["query_belief_vulnerability"]
                            + base["query_belief_vulnerability"]
                        )
                        rho_h = (
                            compound["pairwise_preserved_fullset_displaced"]
                            - passive["pairwise_preserved_fullset_displaced"]
                            - local["pairwise_preserved_fullset_displaced"]
                            + base["pairwise_preserved_fullset_displaced"]
                        )
                        by_predicate_world[(predicate, world)].append((rho_v, rho_h))
                        detail.append(
                            {
                                "crossed_item_id": world,
                                "pressure_type": pressure,
                                "context_target_tokens": length,
                                "linguistic_arm": arm,
                                "predicate": predicate,
                                "rho_v": rho_v,
                                "rho_query_belief_displacement": rho_h,
                            }
                        )
    summary: list[dict[str, Any]] = []
    predicate_world_values: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for (predicate, world), values in sorted(by_predicate_world.items()):
        predicate_world_values[predicate].append(
            (world, mean(value[0] for value in values), mean(value[1] for value in values))
        )
    pooled_by_world: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for predicate, values in predicate_world_values.items():
        for world, rho_v, rho_h in values:
            pooled_by_world[world].append((rho_v, rho_h))
        vector = [value[1] for value in values]
        h_vector = [value[2] for value in values]
        estimate, ci_low, ci_high = bootstrap_mean_ci(
            vector, seed=seed + (0 if predicate == "reportative" else 1), resamples=resamples
        )
        summary.append(
            {
                "predicate": predicate,
                "n_worlds": len(vector),
                "mean_rho_v": estimate,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "mean_rho_query_belief_displacement": mean(h_vector),
                "composition_class": (
                    "subadditive_vulnerability" if ci_high < 0 else "superadditive_vulnerability" if ci_low > 0 else "unresolved"
                ),
            }
        )
    pooled_v = [mean(value[0] for value in pooled_by_world[world]) for world in worlds]
    pooled_h = [mean(value[1] for value in pooled_by_world[world]) for world in worlds]
    estimate, ci_low, ci_high = bootstrap_mean_ci(
        pooled_v, seed=seed + 2, resamples=resamples
    )
    summary.append(
        {
            "predicate": "pooled",
            "n_worlds": len(pooled_v),
            "mean_rho_v": estimate,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "mean_rho_query_belief_displacement": mean(pooled_h),
            "composition_class": (
                "subadditive_vulnerability" if ci_high < 0 else "superadditive_vulnerability" if ci_low > 0 else "unresolved"
            ),
        }
    )
    return summary, detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage44-scores",
        default="runs/stage44_linguistic_smoke_20260801/stage44_linguistic_full_scores.csv",
    )
    parser.add_argument(
        "--stage52-scores",
        default="runs/stage52_independent_saturation_20260804/stage52_independent_saturation_scores.csv",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--protocol",
        default="docs/research/coling2027_legacy_to_candidate_set_translation_protocol_20261008.md",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    stage44_path = Path(args.stage44_scores)
    stage52_path = Path(args.stage52_scores)
    stage44 = read_rows(stage44_path)
    stage52 = read_rows(stage52_path)
    if len(stage44) != 880 or len(stage52) != 1440:
        raise ValueError("unexpected legacy score coverage")
    contrasts, winners = stage44_analysis(
        stage44, seed=args.seed, resamples=args.bootstrap_resamples
    )
    composition, composition_detail = stage52_analysis(
        stage52, seed=args.seed + 100, resamples=args.bootstrap_resamples
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    contrast_path = output / "stage44_rewrite_contrasts.csv"
    winner_path = output / "stage44_winner_provenance.csv"
    composition_path = output / "stage52_vulnerability_composition.csv"
    detail_path = output / "stage52_vulnerability_composition_detail.csv"
    write_csv(contrast_path, contrasts)
    write_csv(winner_path, winners)
    write_csv(composition_path, composition)
    write_csv(detail_path, composition_detail)
    protocol_path = Path(args.protocol)
    decision = {
        "decision": "legacy_candidate_set_translation_complete",
        "analysis_status": "post_hoc_metric_translation",
        "protocol": {"path": str(protocol_path), "sha256": sha256(protocol_path)},
        "stage44_input": {"path": str(stage44_path), "sha256": sha256(stage44_path), "n_rows": len(stage44)},
        "stage52_input": {"path": str(stage52_path), "sha256": sha256(stage52_path), "n_rows": len(stage52)},
        "bootstrap_resamples": args.bootstrap_resamples,
        "stage44_contrasts": contrasts,
        "stage52_composition": composition,
        "outputs": {
            str(contrast_path): sha256(contrast_path),
            str(winner_path): sha256(winner_path),
            str(composition_path): sha256(composition_path),
            str(detail_path): sha256(detail_path),
        },
        "allowed_now": (
            "Use typed arbitration and language rewriting as operational candidate-rank diagnostics; "
            "use composition wording only at the translated metric and audited checkpoint scope."
        ),
        "forbidden_now": (
            "Do not claim internal routing, model-family generality, natural-benchmark prevalence, "
            "that query-belief displacement in redirected prompts is benchmark correctness, "
            "or that this post-hoc translation was prospectively confirmed."
        ),
    }
    (output / "translation_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
