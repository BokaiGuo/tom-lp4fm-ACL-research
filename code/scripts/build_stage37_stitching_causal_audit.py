#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean(rows: list[dict[str, str]], field: str) -> float:
    return sum(float(row[field]) for row in rows) / len(rows)


def _summarize(
    path: str | Path, run_label: str
) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    rows = _read_csv(path)
    groups: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        role = row["stage36_channel_role"]
        key = (
            row["stage34_transport_direction"],
            row["candidate_cell_id"],
            row["layer"],
            row["stage36_alpha"],
            role,
        )
        groups[key].append(row)
    return {
        key: {
            "run_label": run_label,
            "n": len(group),
            "budget": _mean(group, "signed_budget_effect"),
            "argmax": _mean(group, "expected_argmax_success"),
            "leak": _mean(group, "post_off_policy_leak"),
            "target_logit": sum(
                float(row[f"delta_{row['target_channel']}_logprob"]) for row in group
            )
            / len(group),
        }
        for key, group in groups.items()
    }


def _raw_summaries(path: str | Path) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    rows = _read_csv(path)
    groups: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        role = row["stage36_channel_role"]
        delta_source = row["stage36_delta_source"]
        contrast_source = row["stage36_contrast_source"]
        if contrast_source == "source_checkpoint":
            continue
        if role in {"target", "wrong"} and contrast_source != "target_checkpoint":
            continue
        if role == "random" and contrast_source != "random":
            continue
        key = (
            row["stage34_transport_direction"],
            row["candidate_cell_id"],
            row["layer"],
            row["stage36_alpha"],
            f"{delta_source}:{role}",
        )
        groups[key].append(row)
    return {
        key: {
            "n": len(group),
            "budget": _mean(group, "signed_budget_effect"),
            "argmax": _mean(group, "expected_argmax_success"),
            "leak": _mean(group, "post_off_policy_leak"),
            "target_logit": sum(
                float(row[f"delta_{row['target_channel']}_logprob"]) for row in group
            )
            / len(group),
        }
        for key, group in groups.items()
    }


def _raw_item_effects(
    path: str | Path,
) -> dict[tuple[str, str, str, str, str, str], float]:
    effects: dict[tuple[str, str, str, str, str, str], float] = {}
    for row in _read_csv(path):
        role = row["stage36_channel_role"]
        delta_source = row["stage36_delta_source"]
        contrast_source = row["stage36_contrast_source"]
        if contrast_source == "source_checkpoint":
            continue
        if role in {"target", "wrong"} and contrast_source != "target_checkpoint":
            continue
        if role == "random" and contrast_source != "random":
            continue
        key = (
            row["stage34_transport_direction"],
            row["candidate_cell_id"],
            row["layer"],
            row["stage36_alpha"],
            f"{delta_source}:{role}",
            row["item_id"],
        )
        effects[key] = float(row["signed_budget_effect"])
    return effects


def _intervention_item_effects(
    path: str | Path,
) -> dict[tuple[str, str, str, str, str, str], float]:
    effects: dict[tuple[str, str, str, str, str, str], float] = {}
    for row in _read_csv(path):
        key = (
            row["stage34_transport_direction"],
            row["candidate_cell_id"],
            row["layer"],
            row["stage36_alpha"],
            row["stage36_channel_role"],
            row["item_id"],
        )
        effects[key] = float(row["signed_budget_effect"])
    return effects


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot compute a percentile from no values.")
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _paired_bootstrap_mean_ci(
    values: list[float], *, samples: int, seed: int
) -> tuple[float, float, float]:
    if not values:
        raise ValueError("Paired bootstrap requires at least one item.")
    mean = sum(values) / len(values)
    rng = random.Random(seed)
    bootstrap_means = [
        sum(values[rng.randrange(len(values))] for _ in values) / len(values)
        for _ in range(samples)
    ]
    return mean, _percentile(bootstrap_means, 0.025), _percentile(
        bootstrap_means, 0.975
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-37 aligned delta causal rescue.")
    parser.add_argument("--raw-run-dirs", nargs=2, required=True)
    parser.add_argument("--aligned-run-dirs", nargs=2, required=True)
    parser.add_argument("--shuffled-run-dirs", nargs=2, required=True)
    parser.add_argument("--geometry-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--budget-specificity-margin", type=float, default=0.25)
    parser.add_argument("--argmax-specificity-margin", type=float, default=0.05)
    parser.add_argument("--max-leak", type=float, default=0.25)
    parser.add_argument("--low-alpha", type=float, default=1.0)
    parser.add_argument("--high-alpha", type=float, default=2.0)
    parser.add_argument("--min-dose-target-logit-gain", type=float, default=0.2)
    parser.add_argument("--max-dose-leak-increase", type=float, default=0.1)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=370037)
    parser.add_argument("--expected-high-dose-rows", type=int, default=6)
    parser.add_argument("--mode", choices=["real", "mock"], default="real")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    raw_items: dict[tuple[str, str, str, str, str, str], float] = {}
    for directory in args.raw_run_dirs:
        raw.update(_raw_summaries(Path(directory) / "stage36_typed_contrast_effects.csv"))
        raw_items.update(
            _raw_item_effects(Path(directory) / "stage36_typed_contrast_effects.csv")
        )
    aligned: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    shuffled: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    aligned_items: dict[tuple[str, str, str, str, str, str], float] = {}
    shuffled_items: dict[tuple[str, str, str, str, str, str], float] = {}
    for directory in args.aligned_run_dirs:
        effects_path = Path(directory) / "stage36_typed_contrast_effects.csv"
        aligned.update(
            _summarize(effects_path, "aligned")
        )
        aligned_items.update(_intervention_item_effects(effects_path))
    for directory in args.shuffled_run_dirs:
        effects_path = Path(directory) / "stage36_typed_contrast_effects.csv"
        shuffled.update(
            _summarize(effects_path, "shuffled")
        )
        shuffled_items.update(_intervention_item_effects(effects_path))
    geometry_direction = {
        "base_to_instruct": "base_basis_to_instruct",
        "instruct_to_base": "instruct_basis_to_base",
    }
    geometry = {
        (
            geometry_direction.get(row["transport_direction"], row["transport_direction"]),
            row["candidate_cell_id"],
            row["layer"],
        ): row
        for row in _read_csv(args.geometry_summary)
    }

    matrix: list[dict[str, Any]] = []
    group_keys = sorted({key[:4] for key in aligned})
    for direction, candidate_cell_id, layer, alpha_text in group_keys:
        base_key = (direction, candidate_cell_id, layer, alpha_text)
        geometry_key = (direction, candidate_cell_id, layer)
        alpha = float(alpha_text)
        native = raw[base_key + ("target_checkpoint:target",)]
        external = raw[base_key + ("source_checkpoint:target",)]
        aligned_target = aligned[base_key + ("target",)]
        aligned_wrong = aligned[base_key + ("wrong",)]
        aligned_random = aligned[base_key + ("random",)]
        shuffled_target = shuffled[base_key + ("target",)]
        raw_gap = abs(external["budget"] - native["budget"])
        aligned_gap = abs(aligned_target["budget"] - native["budget"])
        shuffled_gap = abs(shuffled_target["budget"] - native["budget"])
        item_prefix = (direction, candidate_cell_id, layer, alpha_text)
        native_by_item = {
            key[-1]: value
            for key, value in raw_items.items()
            if key[:5] == item_prefix + ("target_checkpoint:target",)
        }
        raw_by_item = {
            key[-1]: value
            for key, value in raw_items.items()
            if key[:5] == item_prefix + ("source_checkpoint:target",)
        }
        aligned_by_item = {
            key[-1]: value
            for key, value in aligned_items.items()
            if key[:5] == item_prefix + ("target",)
        }
        shuffled_by_item = {
            key[-1]: value
            for key, value in shuffled_items.items()
            if key[:5] == item_prefix + ("target",)
        }
        paired_items = sorted(
            set(native_by_item)
            & set(raw_by_item)
            & set(aligned_by_item)
            & set(shuffled_by_item)
        )
        improvement_vs_raw = [
            abs(raw_by_item[item] - native_by_item[item])
            - abs(aligned_by_item[item] - native_by_item[item])
            for item in paired_items
        ]
        improvement_vs_shuffled = [
            abs(shuffled_by_item[item] - native_by_item[item])
            - abs(aligned_by_item[item] - native_by_item[item])
            for item in paired_items
        ]
        seed_offset = sum(ord(char) for char in "|".join(item_prefix))
        raw_improvement, raw_ci_low, raw_ci_high = _paired_bootstrap_mean_ci(
            improvement_vs_raw,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed + seed_offset,
        )
        shuffled_improvement, shuffled_ci_low, shuffled_ci_high = (
            _paired_bootstrap_mean_ci(
                improvement_vs_shuffled,
                samples=args.bootstrap_samples,
                seed=args.bootstrap_seed + seed_offset + 1,
            )
        )
        paired_bootstrap_closeness_gate = int(
            raw_ci_low > 0.0 and shuffled_ci_low > 0.0
        )
        geometry_gate = int(geometry[geometry_key]["paired_specificity_gate"])
        causal_closeness_gate = int(aligned_gap < raw_gap and aligned_gap < shuffled_gap)
        budget_specificity_gate = int(
            aligned_target["budget"]
            >= max(aligned_wrong["budget"], aligned_random["budget"])
            + args.budget_specificity_margin
        )
        argmax_specificity_gate = int(
            aligned_target["argmax"]
            >= max(aligned_wrong["argmax"], aligned_random["argmax"])
            + args.argmax_specificity_margin
        )
        leak_gate = int(aligned_target["leak"] <= args.max_leak)
        matrix.append(
            {
                "transport_direction": direction,
                "candidate_cell_id": candidate_cell_id,
                "layer": layer,
                "alpha": alpha,
                "native_target_budget": native["budget"],
                "raw_external_target_budget": external["budget"],
                "aligned_target_budget": aligned_target["budget"],
                "shuffled_target_budget": shuffled_target["budget"],
                "aligned_wrong_budget": aligned_wrong["budget"],
                "aligned_random_budget": aligned_random["budget"],
                "raw_native_gap": raw_gap,
                "aligned_native_gap": aligned_gap,
                "shuffled_native_gap": shuffled_gap,
                "n_paired_items": len(paired_items),
                "paired_improvement_vs_raw": raw_improvement,
                "paired_improvement_vs_raw_ci_low": raw_ci_low,
                "paired_improvement_vs_raw_ci_high": raw_ci_high,
                "paired_improvement_vs_shuffled": shuffled_improvement,
                "paired_improvement_vs_shuffled_ci_low": shuffled_ci_low,
                "paired_improvement_vs_shuffled_ci_high": shuffled_ci_high,
                "aligned_target_argmax": aligned_target["argmax"],
                "aligned_wrong_argmax": aligned_wrong["argmax"],
                "aligned_random_argmax": aligned_random["argmax"],
                "aligned_target_leak": aligned_target["leak"],
                "aligned_target_logit": aligned_target["target_logit"],
                "shuffled_target_logit": shuffled_target["target_logit"],
                "geometry_specificity_gate": geometry_gate,
                "causal_closeness_gate": causal_closeness_gate,
                "paired_bootstrap_closeness_gate": paired_bootstrap_closeness_gate,
                "budget_specificity_gate": budget_specificity_gate,
                "argmax_specificity_gate": argmax_specificity_gate,
                "leak_gate": leak_gate,
                "pre_dose_rescue_gate": int(
                    geometry_gate
                    and paired_bootstrap_closeness_gate
                    and budget_specificity_gate
                    and argmax_specificity_gate
                    and leak_gate
                ),
            }
        )

    by_named: dict[tuple[str, str, str], dict[float, dict[str, Any]]] = defaultdict(dict)
    for row in matrix:
        by_named[(row["transport_direction"], row["candidate_cell_id"], row["layer"])][
            row["alpha"]
        ] = row
    for alpha_rows in by_named.values():
        low = alpha_rows.get(args.low_alpha)
        high = alpha_rows.get(args.high_alpha)
        if not low or not high:
            continue
        high["dose_response_gate"] = int(
            high["aligned_target_logit"]
            >= low["aligned_target_logit"] + args.min_dose_target_logit_gain
            and high["aligned_target_argmax"] >= low["aligned_target_argmax"]
            and high["aligned_target_leak"]
            <= low["aligned_target_leak"] + args.max_dose_leak_increase
        )
        low["dose_response_gate"] = 0
    for row in matrix:
        row.setdefault("dose_response_gate", 0)
        row["gauge_rescue_gate"] = int(
            row["alpha"] == args.high_alpha
            and row["pre_dose_rescue_gate"]
            and row["dose_response_gate"]
        )

    high_rows = [row for row in matrix if row["alpha"] == args.high_alpha]
    coverage_complete = len(high_rows) == args.expected_high_dose_rows
    n_passed = sum(row["gauge_rescue_gate"] for row in high_rows)
    n_mean_passed = sum(
        row["alpha"] == args.high_alpha
        and row["geometry_specificity_gate"]
        and row["causal_closeness_gate"]
        and row["budget_specificity_gate"]
        and row["argmax_specificity_gate"]
        and row["leak_gate"]
        and row["dose_response_gate"]
        for row in matrix
    )
    if args.mode == "mock":
        decision_name = "stage37_mock_stitching_causal_audit_wiring_only"
    elif not coverage_complete:
        decision_name = "stage37_partial_directional_bootstrap_pre_audit"
    else:
        if n_passed == len(high_rows) and high_rows:
            decision_name = "stage37_coordinate_gauge_causal_rescue_supported"
        elif n_passed:
            decision_name = "stage37_partial_coordinate_gauge_causal_rescue"
        else:
            decision_name = "stage37_coordinate_gauge_not_sufficient_for_causal_rescue"
    decision = {
        "decision": decision_name,
        "mode": args.mode,
        "readiness": (
            "mock_wiring_only"
            if args.mode == "mock"
            else (
                "validated_real_heldout_stitching_causal_discriminator"
                if coverage_complete
                else "validated_real_partial_directional_audit"
            )
        ),
        "n_matrix_rows": len(matrix),
        "n_high_dose_rows": len(high_rows),
        "expected_high_dose_rows": args.expected_high_dose_rows,
        "coverage_complete": coverage_complete,
        "n_mean_level_gauge_rescue_rows": n_mean_passed,
        "n_gauge_rescue_rows": n_passed,
        "causal_rescue_statistic": "item_paired_bootstrap_absolute_native_error_improvement",
        "bootstrap_samples": args.bootstrap_samples,
        "allowed_now": (
            "Use this output only to validate evaluator wiring."
            if args.mode == "mock"
            else (
                "Use this direction-level result only as an early discriminator; wait for complete bidirectional coverage before the paper-facing mechanism verdict."
                if not coverage_complete
                else (
                "Checkpoint transport asymmetry is substantially explained by a held-out learned coordinate map."
                if n_passed == len(high_rows) and high_rows
                else (
                    "Held-out coordinate alignment causally rescues only a subset of named rows; the mechanism is mixed rather than a global gauge."
                    if n_passed
                    else "Held-out linear coordinate alignment is not item-paired bootstrap sufficient for causal rescue; geometry is alignable but functional rewiring or nonlinear alignment remains necessary."
                )
                )
            )
        ),
        "forbidden_now": "Do not infer global representational equivalence or belief-controller transfer from a local low-rank stitch.",
    }
    _write_csv(output_dir / "stage37_stitching_causal_matrix.csv", matrix)
    (output_dir / "stage37_stitching_causal_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    report = (
        "# Stage-37 stitching causal audit\n\n"
        f"- Decision: `{decision_name}`\n"
        f"- Mean-level gauge-rescue high-dose rows: `{n_mean_passed}/{len(high_rows)}`\n"
        f"- Item-paired bootstrap gauge-rescue high-dose rows: `{n_passed}/{len(high_rows)}`\n"
        f"- Expected high-dose rows: `{args.expected_high_dose_rows}`\n"
        f"- Coverage complete: `{coverage_complete}`\n"
        f"- Dose-stratified matrix rows: `{len(matrix)}`\n\n"
        f"{decision['allowed_now']}\n\n{decision['forbidden_now']}\n"
    )
    (output_dir / "stage37_stitching_causal_report.md").write_text(
        report, encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
