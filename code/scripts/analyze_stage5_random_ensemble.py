#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any, Iterable


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else default


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = q * (len(ordered) - 1)
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    frac = index - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _discover_dirs(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    seen = set()
    for pattern in patterns:
        matches = glob.glob(pattern) if any(ch in pattern for ch in "*?[") else [pattern]
        for item in matches:
            path = Path(item)
            if not (path / "query_binding_steering_overview.csv").exists():
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            out.append(path)
    return sorted(out)


def _intervention_seed(intervention: str, metrics: dict[str, Any]) -> str:
    for prefix in ("steer_random_seed", "erase_random_seed"):
        if intervention.startswith(prefix):
            return intervention.removeprefix(prefix)
    if intervention in {"steer_random", "erase_random"}:
        return str(metrics.get("random_direction_seed", "legacy"))
    return ""


def _summary_argmax_by_intervention(summary: list[dict[str, str]]) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for row in summary:
        groups.setdefault(row["intervention"], []).append(_float(row, "changed_argmax_rate"))
    return {key: _mean(values) for key, values in groups.items()}


def _run_rows(run_dir: Path) -> list[dict[str, Any]]:
    metrics_path = run_dir / "query_binding_probe_direction_metrics.json"
    metrics = _read_json(metrics_path) if metrics_path.exists() else {}
    overview = _read_csv(run_dir / "query_binding_steering_overview.csv")
    summary_path = run_dir / "query_binding_steering_summary.csv"
    argmax = _summary_argmax_by_intervention(_read_csv(summary_path)) if summary_path.exists() else {}
    alpha_fallback = 0.0
    effects_path = run_dir / "query_binding_steering_effects.csv"
    if effects_path.exists():
        effects = _read_csv(effects_path)
        if effects:
            alpha_fallback = _float(effects[0], "alpha", 0.0)
    rows = []
    for row in overview:
        intervention = row["intervention"]
        alpha = metrics.get("alpha")
        if alpha is None:
            alpha = _float(row, "alpha", alpha_fallback)
        rows.append(
            {
                "run_dir": str(run_dir),
                "alpha": float(alpha),
                "intervention": intervention,
                "random_direction_seed": _intervention_seed(intervention, metrics),
                "direction_unit_sha256": metrics.get("direction_unit_sha256", ""),
                "random_direction_unit_sha256": (
                    metrics.get("random_direction_unit_sha256_by_seed", {}).get(
                        _intervention_seed(intervention, metrics), ""
                    )
                    or metrics.get("random_direction_unit_sha256", "")
                ),
                "mean_delta_binding_margin": _float(row, "mean_delta_binding_margin"),
                "mean_delta_queried_belief_logprob": _float(
                    row, "mean_delta_queried_belief_logprob"
                ),
                "mean_max_competitor_delta_logprob": _float(
                    row, "mean_max_competitor_delta_logprob"
                ),
                "changed_argmax_rate": argmax.get(intervention, 0.0),
            }
        )
    return rows


def _summary_rows(run_dir: Path) -> list[dict[str, Any]]:
    metrics_path = run_dir / "query_binding_probe_direction_metrics.json"
    metrics = _read_json(metrics_path) if metrics_path.exists() else {}
    summary_path = run_dir / "query_binding_steering_summary.csv"
    if not summary_path.exists():
        return []
    rows = []
    for row in _read_csv(summary_path):
        intervention = row["intervention"]
        alpha = metrics.get("alpha")
        if alpha is None:
            alpha = _float(row, "alpha", 0.0)
        rows.append(
            {
                "run_dir": str(run_dir),
                "alpha": float(alpha),
                "pressure_type": row.get("pressure_type", ""),
                "info_level": row.get("info_level", ""),
                "context_target_tokens": int(float(row.get("context_target_tokens", 0))),
                "intervention": intervention,
                "random_direction_seed": _intervention_seed(intervention, metrics),
                "mean_delta_binding_margin": _float(row, "mean_delta_binding_margin"),
                "mean_delta_queried_belief_logprob": _float(
                    row, "mean_delta_queried_belief_logprob"
                ),
                "mean_delta_reality_logprob": _float(row, "mean_delta_reality_logprob"),
                "mean_delta_other_agent_logprob": _float(
                    row, "mean_delta_other_agent_logprob"
                ),
                "mean_delta_object_distractor_logprob": _float(
                    row, "mean_delta_object_distractor_logprob"
                ),
                "changed_argmax_rate": _float(row, "changed_argmax_rate"),
            }
        )
    return rows


def _is_random_steer(intervention: str) -> bool:
    return intervention == "steer_random" or intervention.startswith("steer_random_seed")


def _is_random_erase(intervention: str) -> bool:
    return intervention == "erase_random" or intervention.startswith("erase_random_seed")


def _aggregate(rows: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_alpha: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_alpha.setdefault(float(row["alpha"]), []).append(row)
    alpha_rows = []
    for alpha, group in sorted(by_alpha.items()):
        source = [r for r in group if r["intervention"] == "steer_source"]
        target = [r for r in group if r["intervention"] == "steer_target"]
        erase = [r for r in group if r["intervention"] == "erase_belief"]
        random_steers = [r for r in group if _is_random_steer(str(r["intervention"]))]
        random_erases = [r for r in group if _is_random_erase(str(r["intervention"]))]
        source_delta = _mean([float(r["mean_delta_binding_margin"]) for r in source])
        target_delta = _mean([float(r["mean_delta_binding_margin"]) for r in target])
        belief_mean_abs = (abs(source_delta) + abs(target_delta)) / 2.0
        random_abs = [abs(float(r["mean_delta_binding_margin"])) for r in random_steers]
        random_erase_abs = [abs(float(r["mean_delta_binding_margin"])) for r in random_erases]
        erase_delta = _mean([float(r["mean_delta_binding_margin"]) for r in erase])
        mean_argmax = _mean(
            [float(r["changed_argmax_rate"]) for r in source + target]
        )
        random_p95 = _quantile(random_abs, 0.95)
        random_erase_p95 = _quantile(random_erase_abs, 0.95)
        n_random_dirs = len({r["random_direction_seed"] for r in random_steers})
        bidirectional = source_delta > 0 and target_delta < 0
        random_calibrated = (
            n_random_dirs >= args.min_random_dirs
            and belief_mean_abs > random_p95 + args.min_random_gap
        )
        erasure_pass = (
            abs(erase_delta) >= args.min_erasure_abs
            and abs(erase_delta) > random_erase_p95 + args.min_erasure_gap
        )
        argmax_pass = mean_argmax >= args.min_argmax_change
        alpha_rows.append(
            {
                "alpha": alpha,
                "n_random_dirs": n_random_dirs,
                "source_delta_binding": source_delta,
                "target_delta_binding": target_delta,
                "belief_mean_abs_steering": belief_mean_abs,
                "random_abs_mean": _mean(random_abs),
                "random_abs_p50": _quantile(random_abs, 0.50),
                "random_abs_p90": _quantile(random_abs, 0.90),
                "random_abs_p95": random_p95,
                "random_abs_max": max(random_abs) if random_abs else 0.0,
                "erase_belief_delta_binding": erase_delta,
                "random_erase_abs_p95": random_erase_p95,
                "mean_argmax_change": mean_argmax,
                "bidirectional_sign_passed": int(bidirectional),
                "random_ensemble_passed": int(random_calibrated),
                "argmax_passed": int(argmax_pass),
                "erasure_passed": int(erasure_pass),
                "causal_candidate_passed": int(
                    bidirectional and random_calibrated and argmax_pass and erasure_pass
                ),
            }
        )
    calibrated = [r for r in alpha_rows if int(r["random_ensemble_passed"])]
    causal = [r for r in alpha_rows if int(r["causal_candidate_passed"])]
    enough_random = any(int(r["n_random_dirs"]) >= args.min_random_dirs for r in alpha_rows)
    if causal:
        decision = "final_token_random_calibrated_causal_candidate"
        paper_action = "main_text_answer_state_arbitration_candidate"
    elif calibrated:
        decision = "final_token_random_calibrated_margin_only"
        paper_action = "main_text_boundary_or_appendix_pending_argmax_erasure"
    elif enough_random:
        decision = "final_token_random_ensemble_not_selective"
        paper_action = "boundary_evidence_not_causal_mechanism"
    else:
        decision = "final_token_random_ensemble_not_ready"
        paper_action = "do_not_use_for_random_calibrated_claim"
    decision_obj = {
        "decision": decision,
        "paper_action": paper_action,
        "min_random_dirs": args.min_random_dirs,
        "min_random_gap": args.min_random_gap,
        "min_argmax_change": args.min_argmax_change,
        "min_erasure_abs": args.min_erasure_abs,
        "min_erasure_gap": args.min_erasure_gap,
        "n_alpha_cells": len(alpha_rows),
    }
    return alpha_rows, decision_obj


def _aggregate_cells(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    groups: dict[tuple[float, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            float(row["alpha"]),
            str(row["pressure_type"]),
            str(row["info_level"]),
            int(row["context_target_tokens"]),
        )
        groups.setdefault(key, []).append(row)

    out = []
    for (alpha, pressure, info, length), group in sorted(groups.items()):
        source = [r for r in group if r["intervention"] == "steer_source"]
        target = [r for r in group if r["intervention"] == "steer_target"]
        erase = [r for r in group if r["intervention"] == "erase_belief"]
        random_steers = [r for r in group if _is_random_steer(str(r["intervention"]))]
        random_erases = [r for r in group if _is_random_erase(str(r["intervention"]))]

        source_delta = _mean([float(r["mean_delta_binding_margin"]) for r in source])
        target_delta = _mean([float(r["mean_delta_binding_margin"]) for r in target])
        belief_mean_abs = (abs(source_delta) + abs(target_delta)) / 2.0
        random_abs = [abs(float(r["mean_delta_binding_margin"])) for r in random_steers]
        random_erase_abs = [abs(float(r["mean_delta_binding_margin"])) for r in random_erases]
        erase_delta = _mean([float(r["mean_delta_binding_margin"]) for r in erase])
        mean_argmax = _mean(
            [float(r["changed_argmax_rate"]) for r in source + target]
        )
        n_random_dirs = len({r["random_direction_seed"] for r in random_steers})
        random_p95 = _quantile(random_abs, 0.95)
        random_erase_p95 = _quantile(random_erase_abs, 0.95)
        bidirectional = source_delta > 0 and target_delta < 0
        random_calibrated = (
            n_random_dirs >= args.min_random_dirs
            and belief_mean_abs > random_p95 + args.min_random_gap
        )
        erasure_pass = (
            abs(erase_delta) >= args.min_erasure_abs
            and abs(erase_delta) > random_erase_p95 + args.min_erasure_gap
        )
        argmax_pass = mean_argmax >= args.min_argmax_change
        out.append(
            {
                "alpha": alpha,
                "pressure_type": pressure,
                "info_level": info,
                "context_target_tokens": length,
                "n_random_dirs": n_random_dirs,
                "source_delta_binding": source_delta,
                "target_delta_binding": target_delta,
                "belief_mean_abs_steering": belief_mean_abs,
                "random_abs_p95": random_p95,
                "erase_belief_delta_binding": erase_delta,
                "random_erase_abs_p95": random_erase_p95,
                "mean_argmax_change": mean_argmax,
                "bidirectional_sign_passed": int(bidirectional),
                "random_ensemble_passed": int(random_calibrated),
                "argmax_passed": int(argmax_pass),
                "erasure_passed": int(erasure_pass),
                "causal_candidate_passed": int(
                    bidirectional and random_calibrated and argmax_pass and erasure_pass
                ),
            }
        )
    return out


def _write_report(
    path: Path,
    alpha_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
    decision: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    lines = [
        "# Stage-5 Final-Token Random Ensemble Calibration",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Paper action: `{decision['paper_action']}`",
        f"- Source patterns: `{', '.join(args.run_dirs)}`",
        "",
        "## Alpha Summary",
        "",
        "| alpha | n random | belief abs | random p95 | source | target | argmax | erase | random gate | causal gate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in alpha_rows:
        lines.append(
            f"| {row['alpha']:.3g} | {int(row['n_random_dirs'])} | "
            f"{row['belief_mean_abs_steering']:.4f} | {row['random_abs_p95']:.4f} | "
            f"{row['source_delta_binding']:.4f} | {row['target_delta_binding']:.4f} | "
            f"{row['mean_argmax_change']:.4f} | {row['erase_belief_delta_binding']:.4f} | "
            f"{int(row['random_ensemble_passed'])} | {int(row['causal_candidate_passed'])} |"
        )
    if cell_rows:
        lines.extend(
            [
                "",
                "## Cell-Level Calibration",
                "",
                (
                    "Cell-level rows prevent an alpha-level mean from hiding "
                    "condition-specific random-direction failures."
                ),
                "",
                "| alpha | info | length | belief abs | random p95 | source | target | argmax | erase | random gate | causal gate |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in cell_rows:
            lines.append(
                f"| {row['alpha']:.3g} | {row['info_level']} | "
                f"{int(row['context_target_tokens'])} | "
                f"{row['belief_mean_abs_steering']:.4f} | {row['random_abs_p95']:.4f} | "
                f"{row['source_delta_binding']:.4f} | {row['target_delta_binding']:.4f} | "
                f"{row['mean_argmax_change']:.4f} | {row['erase_belief_delta_binding']:.4f} | "
                f"{int(row['random_ensemble_passed'])} | {int(row['causal_candidate_passed'])} |"
            )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "Allowed wording:",
            "",
            "```text",
            (
                "Final-token belief-direction steering is evaluated against a "
                "distribution of orthogonal random directions across alpha values. "
                "A main causal claim requires a non-saturating alpha where "
                "bidirectional belief steering exceeds the random-direction "
                "distribution and also changes argmax or erasure behavior."
            ),
            "```",
            "",
            "Forbidden wording:",
            "",
            "```text",
            "A single random direction is enough to establish selective causal control.",
            "Large final-token margin movement alone proves a belief-control mechanism.",
            "```",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Stage-5 final-token random-direction ensemble and alpha sweep."
    )
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-random-dirs", type=int, default=5)
    parser.add_argument("--min-random-gap", type=float, default=0.0)
    parser.add_argument("--min-argmax-change", type=float, default=0.05)
    parser.add_argument("--min-erasure-abs", type=float, default=0.05)
    parser.add_argument("--min-erasure-gap", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dirs = _discover_dirs(args.run_dirs)
    if not run_dirs:
        raise SystemExit("No run directories with query_binding_steering_overview.csv found.")
    run_rows = []
    cell_input_rows = []
    for run_dir in run_dirs:
        run_rows.extend(_run_rows(run_dir))
        cell_input_rows.extend(_summary_rows(run_dir))
    alpha_rows, decision = _aggregate(run_rows, args)
    cell_rows = _aggregate_cells(cell_input_rows, args)
    decision["n_cell_rows"] = len(cell_rows)
    decision["n_cell_random_calibrated"] = sum(
        int(row["random_ensemble_passed"]) for row in cell_rows
    )
    decision["n_cell_causal_candidates"] = sum(
        int(row["causal_candidate_passed"]) for row in cell_rows
    )
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage5_random_ensemble_runs.csv", run_rows)
    _write_csv(output_dir / "stage5_random_ensemble_alpha_summary.csv", alpha_rows)
    if cell_rows:
        _write_csv(output_dir / "stage5_random_ensemble_cell_summary.csv", cell_rows)
    _write_json(output_dir / "stage5_random_ensemble_decision.json", decision)
    _write_report(
        output_dir / "stage5_random_ensemble_report.md",
        alpha_rows,
        cell_rows,
        decision,
        args,
    )
    print(f"wrote Stage-5 random ensemble calibration to {output_dir}")


if __name__ == "__main__":
    main()
