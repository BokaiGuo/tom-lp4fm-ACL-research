#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


STORY_SURFACES = {
    "queried_agent",
    "object_name",
    "source",
    "target",
    "all_binding_markers",
    "story_queried_agent_initial",
    "story_object_name_initial",
    "story_source_initial",
    "story_mover_agent",
    "story_object_name_move",
    "story_source_move",
    "story_target_move",
    "query_queried_agent",
    "query_object_name",
    "initial_belief_binding",
    "move_reality_binding",
    "query_binding",
    "story_object_name_all",
    "story_location_all",
    "story_queried_agent_all",
    "distractor_object_binding",
}
DESCRIPTION_SURFACES = {"description_first", "description_last"}
RANDOM_SURFACES = {"random_token"}


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _csv_set(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _filter_rows(
    rows: list[dict[str, str]],
    pressure_types: set[str] | None = None,
    lengths: set[str] | None = None,
    info_levels: set[str] | None = None,
) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if pressure_types and row.get("pressure_type") not in pressure_types:
            continue
        if lengths and str(row.get("context_target_tokens")) not in lengths:
            continue
        if info_levels and row.get("info_level") not in info_levels:
            continue
        out.append(row)
    return out


def _write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in ("", None):
        return default
    return float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _safe_max(values: list[float]) -> float:
    return max(values) if values else 0.0


def _probe_metrics(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _probe_gate_values(
    probe_metrics: dict[str, Any],
    hard_summary: list[dict[str, str]],
) -> dict[str, float]:
    selectivity = float(probe_metrics["test_accuracy_minus_shuffled"])
    test_accuracy = float(probe_metrics["probe"]["test_accuracy"])
    role_rows = [
        row for row in hard_summary if row.get("probe") == "role_coded_probe"
    ]
    by_cell: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in role_rows:
        key = (row["pressure_type"], str(row["context_target_tokens"]))
        by_cell[key][row["info_level"]] = _float(
            row, "mean_source_minus_target_margin"
        )
    l3_l1_diffs = []
    mis_l3_abs_diffs = []
    for values in by_cell.values():
        if "L3" in values and "L1" in values:
            l3_l1_diffs.append(values["L3"] - values["L1"])
        for info, value in values.items():
            if info.startswith("L3-mis") and "L3" in values:
                mis_l3_abs_diffs.append(abs(value - values["L3"]))
    return {
        "probe_selectivity": selectivity,
        "probe_test_accuracy": test_accuracy,
        "hard_l3_minus_l1_margin": _mean(l3_l1_diffs),
        "hard_mis_abs_shift_from_l3": _mean(mis_l3_abs_diffs),
    }


def _surface_values(summary: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    by_surface: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in summary:
        surface = row["surface"]
        by_surface[surface]["delta"].append(_float(row, "mean_patch_delta_vs_corrupt"))
        by_surface[surface]["recovery"].append(
            _float(row, "mean_recovery_fraction")
        )
    return {
        surface: {
            "mean_delta": _mean(values["delta"]),
            "mean_recovery": _mean(values["recovery"]),
            "max_delta": _safe_max(values["delta"]),
            "max_recovery": _safe_max(values["recovery"]),
        }
        for surface, values in by_surface.items()
    }


def _patch_gate_values(summary: list[dict[str, str]]) -> dict[str, float]:
    surfaces = _surface_values(summary)
    story_delta = _safe_max(
        [values["mean_delta"] for key, values in surfaces.items() if key in STORY_SURFACES]
    )
    story_recovery = _safe_max(
        [
            values["mean_recovery"]
            for key, values in surfaces.items()
            if key in STORY_SURFACES
        ]
    )
    description_delta = _safe_max(
        [
            values["mean_delta"]
            for key, values in surfaces.items()
            if key in DESCRIPTION_SURFACES
        ]
    )
    description_recovery = _safe_max(
        [
            values["mean_recovery"]
            for key, values in surfaces.items()
            if key in DESCRIPTION_SURFACES
        ]
    )
    random_delta = _safe_max(
        [values["mean_delta"] for key, values in surfaces.items() if key in RANDOM_SURFACES]
    )
    random_recovery = _safe_max(
        [
            values["mean_recovery"]
            for key, values in surfaces.items()
            if key in RANDOM_SURFACES
        ]
    )
    return {
        "story_surface_delta": story_delta,
        "story_surface_recovery": story_recovery,
        "description_surface_delta": description_delta,
        "description_surface_recovery": description_recovery,
        "random_surface_delta": random_delta,
        "random_surface_recovery": random_recovery,
        "story_minus_random_delta": story_delta - random_delta,
        "story_minus_description_delta": story_delta - description_delta,
        "description_minus_story_delta": description_delta - story_delta,
    }


def _infer_patch_mode(report_path: str | Path | None) -> str:
    if not report_path:
        return "unknown"
    path = Path(report_path)
    if not path.exists():
        return "unknown"
    text = path.read_text(encoding="utf-8")
    if "Mode: `mock`" in text:
        return "mock"
    if "Mode: `hidden-state`" in text:
        return "hidden_state"
    return "unknown"


def _evidence_scope(
    requested_scope: str,
    probe_metrics: dict[str, Any],
    patch_mode: str,
    patch_summary: list[dict[str, str]],
) -> str:
    if requested_scope != "auto":
        return requested_scope
    probe_mode = str(probe_metrics.get("mode", ""))
    if probe_mode == "mock" or patch_mode == "mock":
        return "scaffold"
    if probe_mode != "hidden_state" or patch_mode != "hidden_state":
        return "blocked"
    n_train = int(probe_metrics.get("n_train", 0))
    n_test = int(probe_metrics.get("n_test", 0))
    n_hard = int(probe_metrics.get("n_hard", 0))
    patch_n = sum(int(row.get("n", "0")) for row in patch_summary)
    if n_train < 100 or n_test < 100 or n_hard < 100 or patch_n < 40:
        return "smoke"
    return "real"


def _gate_rows(values: dict[str, float], args: argparse.Namespace) -> list[dict[str, Any]]:
    gates = [
        (
            "probe_selective",
            values["probe_selectivity"],
            args.min_probe_selectivity,
            ">=",
            "Probe test accuracy exceeds shuffled-label control.",
        ),
        (
            "probe_test_accuracy",
            values["probe_test_accuracy"],
            args.min_probe_test_accuracy,
            ">=",
            "Probe is usable on held-out classification rows.",
        ),
        (
            "belief_margin_l3_gt_l1",
            values["hard_l3_minus_l1_margin"],
            args.min_hard_l3_l1_margin_lift,
            ">=",
            "L3 hard rows have stronger queried-belief margin than L1.",
        ),
        (
            "misdirection_probe_stability",
            values["hard_mis_abs_shift_from_l3"],
            args.max_mis_probe_shift,
            "<=",
            "Belief probe remains stable under promoted misdirection rows.",
        ),
        (
            "story_patch_beats_random",
            values["story_minus_random_delta"],
            args.min_story_vs_random_delta,
            ">=",
            "Story/binding surfaces beat random-token patching.",
        ),
        (
            "story_patch_beats_description",
            values["story_minus_description_delta"],
            args.min_story_vs_description_delta,
            ">=",
            "Story/binding surfaces beat description-only steering.",
        ),
        (
            "random_control_bounded",
            values["random_surface_recovery"],
            args.max_random_recovery,
            "<=",
            "Random-token recovery remains bounded.",
        ),
    ]
    out = []
    for name, value, threshold, direction, interpretation in gates:
        passed = value >= threshold if direction == ">=" else value <= threshold
        out.append(
            {
                "gate": name,
                "value": value,
                "threshold": threshold,
                "direction": direction,
                "passed": int(passed),
                "interpretation": interpretation,
            }
        )
    return out


def _verdict(
    scope: str,
    gates: list[dict[str, Any]],
    values: dict[str, float],
) -> tuple[str, list[str], list[str]]:
    passed = {row["gate"]: bool(int(row["passed"])) for row in gates}
    reasons: list[str] = []
    allowed: list[str] = []
    if scope == "scaffold":
        return (
            "scaffold_only",
            ["At least one input is mock/scaffold; numeric gates are code-path diagnostics only."],
            ["The Stage-3 evaluator can read probe and patching outputs without promoting mock evidence."],
        )
    if scope == "smoke":
        return (
            "engineering_smoke_only",
            ["Hidden-state or patching outputs are too small for a paper-scale mechanism claim."],
            ["The real code path is exercised; use the same evaluator on full promoted 7B outputs."],
        )
    if scope == "blocked":
        return (
            "blocked_missing_real_evidence",
            ["Required hidden-state probe or hidden-state patching evidence is missing."],
            ["Stage-3 remains pending."],
        )

    required_probe = (
        passed["probe_selective"]
        and passed["probe_test_accuracy"]
        and passed["belief_margin_l3_gt_l1"]
        and passed["misdirection_probe_stability"]
    )
    patch_story = (
        passed["story_patch_beats_random"]
        and passed["story_patch_beats_description"]
        and passed["random_control_bounded"]
    )
    nonspecific = not passed["random_control_bounded"]
    description_only = (
        values["description_minus_story_delta"] > 0
        and not passed["story_patch_beats_description"]
    )
    if required_probe and patch_story:
        verdict = "mechanism_supported_candidate"
        allowed.append(
            "Policy compliance and queried-belief binding are candidate-dissociated in promoted rows."
        )
        allowed.append(
            "Story-relative patching is more selective than description/random controls."
        )
    elif required_probe and description_only:
        verdict = "policy_steering_only"
        reasons.append("Description surfaces dominate story/binding surfaces.")
        allowed.append(
            "The evidence supports task/policy steering more than belief-binding rescue."
        )
    elif nonspecific:
        verdict = "nonspecific_activation_transfer"
        reasons.append("Random-token recovery is too high for a selective causal claim.")
        allowed.append("The patching effect is not selective enough for a mechanism claim.")
    elif not required_probe:
        verdict = "behavioral_or_probe_blocked"
        reasons.append("Probe gates did not jointly establish selective belief decodability.")
        allowed.append("Keep the paper at behavioral benchmark or probe-negative framing.")
    else:
        verdict = "mechanism_blocked"
        reasons.append("Probe and patch gates do not align.")
        allowed.append("Do not claim representation protection.")
    return verdict, reasons, allowed


def _plot(gates: list[dict[str, Any]], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    names = [row["gate"] for row in gates]
    margins = []
    colors = []
    for row in gates:
        value = float(row["value"])
        threshold = float(row["threshold"])
        if row["direction"] == ">=":
            margin = value - threshold
        else:
            margin = threshold - value
        margins.append(margin)
        colors.append("#4C78A8" if margin >= 0 else "#E45756")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(names, margins, color=colors)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Gate margin")
    ax.set_title("Stage-3 mechanism gate diagnostics")
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_stage3_gate_margins.png", dpi=180)
    plt.close(fig)


def _write_report(
    output_dir: Path,
    scope: str,
    verdict: str,
    reasons: list[str],
    allowed: list[str],
    gates: list[dict[str, Any]],
    values: dict[str, float],
) -> None:
    lines = [
        "# Stage-3 Mechanism Verdict Report",
        "",
        f"- Evidence scope: `{scope}`",
        f"- Verdict: `{verdict}`",
        "",
        "## Gate Table",
        "",
        "| gate | value | threshold | direction | passed |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in gates:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["gate"],
                    f"{float(row['value']):.4f}",
                    f"{float(row['threshold']):.4f}",
                    row["direction"],
                    str(row["passed"]),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Derived Values", "", "```json"])
    lines.append(json.dumps(values, indent=2, sort_keys=True))
    lines.extend(["```", "", "## Allowed Claims", ""])
    lines.extend(f"- {claim}" for claim in allowed)
    if reasons:
        lines.extend(["", "## Blocking Reasons", ""])
        lines.extend(f"- {reason}" for reason in reasons)
    lines.extend(
        [
            "",
            "## Forbidden Claims",
            "",
            "- Do not treat scaffold, mock, or tiny smoke evidence as a mechanism result.",
            "- Do not claim belief-representation protection unless probe selectivity and patch selectivity both pass on real promoted 7B rows.",
            "- Do not interpret description-only patch recovery as story-level belief-binding rescue.",
            "",
        ]
    )
    (output_dir / "stage3_mechanism_verdict_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage-3 probe and patching evidence against PSB mechanism gates."
    )
    parser.add_argument("--probe-metrics", required=True)
    parser.add_argument("--hard-probe-summary", required=True)
    parser.add_argument("--patch-summary", required=True)
    parser.add_argument("--patch-report", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--evidence-scope",
        choices=["auto", "scaffold", "smoke", "real", "blocked"],
        default="auto",
    )
    parser.add_argument("--min-probe-selectivity", type=float, default=0.10)
    parser.add_argument("--min-probe-test-accuracy", type=float, default=0.60)
    parser.add_argument("--min-hard-l3-l1-margin-lift", type=float, default=0.20)
    parser.add_argument("--max-mis-probe-shift", type=float, default=0.75)
    parser.add_argument("--min-story-vs-random-delta", type=float, default=0.20)
    parser.add_argument("--min-story-vs-description-delta", type=float, default=0.05)
    parser.add_argument("--max-random-recovery", type=float, default=0.30)
    parser.add_argument(
        "--pressure-types",
        default="",
        help="Optional comma-separated pressure_type filter for hard probe and patch rows.",
    )
    parser.add_argument(
        "--lengths",
        default="",
        help="Optional comma-separated context_target_tokens filter.",
    )
    parser.add_argument(
        "--hard-info-levels",
        default="",
        help=(
            "Optional comma-separated hard probe info_level filter. Use this "
            "for cell-specific verdicts, e.g. L1,L3,L3-mis-reality."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_metrics = _probe_metrics(args.probe_metrics)
    pressure_filter = _csv_set(args.pressure_types) if args.pressure_types else None
    length_filter = _csv_set(args.lengths) if args.lengths else None
    info_filter = _csv_set(args.hard_info_levels) if args.hard_info_levels else None
    hard_summary = _filter_rows(
        _read_csv(args.hard_probe_summary),
        pressure_types=pressure_filter,
        lengths=length_filter,
        info_levels=info_filter,
    )
    patch_summary = _filter_rows(
        _read_csv(args.patch_summary),
        pressure_types=pressure_filter,
        lengths=length_filter,
    )
    if not hard_summary:
        raise SystemExit("No hard-probe rows remain after filters.")
    if not patch_summary:
        raise SystemExit("No patch-summary rows remain after filters.")
    patch_mode = _infer_patch_mode(args.patch_report)
    scope = _evidence_scope(args.evidence_scope, probe_metrics, patch_mode, patch_summary)
    values = {
        **_probe_gate_values(probe_metrics, hard_summary),
        **_patch_gate_values(patch_summary),
    }
    gates = _gate_rows(values, args)
    verdict, reasons, allowed = _verdict(scope, gates, values)
    payload = {
        "evidence_scope": scope,
        "verdict": verdict,
        "blocking_reasons": reasons,
        "allowed_claims": allowed,
        "derived_values": values,
        "gates": gates,
        "inputs": {
            "probe_metrics": args.probe_metrics,
            "hard_probe_summary": args.hard_probe_summary,
            "patch_summary": args.patch_summary,
            "patch_report": args.patch_report or "",
            "pressure_types": args.pressure_types,
            "lengths": args.lengths,
            "hard_info_levels": args.hard_info_levels,
        },
    }
    (output_dir / "stage3_mechanism_verdict.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_dir / "stage3_gate_table.csv", gates)
    _plot(gates, output_dir)
    _write_report(output_dir, scope, verdict, reasons, allowed, gates, values)
    print(f"verdict: {verdict}")
    print(f"evidence_scope: {scope}")
    print(f"wrote report to {output_dir / 'stage3_mechanism_verdict_report.md'}")


if __name__ == "__main__":
    main()
