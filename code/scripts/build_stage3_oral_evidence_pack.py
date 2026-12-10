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


def _read_csv_if_exists(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    return _read_csv(p)


def _read_json_if_exists(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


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


def _float(row: dict[str, str] | None, key: str, default: float | None = None) -> float | None:
    if row is None:
        return default
    value = row.get(key, "")
    if value in ("", None):
        return default
    return float(value)


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _promotion_cells(rows: list[dict[str, str]], model_label: str) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row.get("model") == model_label
        and row.get("promotion_decision") == "mechanism_candidate"
    ]


def _probe_index(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], dict[str, str]]:
    return {
        (
            row["probe"],
            row["pressure_type"],
            row["info_level"],
            str(row["context_target_tokens"]),
        ): row
        for row in rows
    }


def _patch_index(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        key = (row["pressure_type"], str(row["context_target_tokens"]))
        surface = row["surface"]
        delta = _float(row, "mean_patch_delta_vs_corrupt")
        recovery = _float(row, "mean_recovery_fraction")
        if delta is None:
            continue
        if surface in STORY_SURFACES:
            grouped[key]["story_delta"].append(delta)
            if recovery is not None:
                grouped[key]["story_recovery"].append(recovery)
        elif surface in DESCRIPTION_SURFACES:
            grouped[key]["description_delta"].append(delta)
            if recovery is not None:
                grouped[key]["description_recovery"].append(recovery)
        elif surface in RANDOM_SURFACES:
            grouped[key]["random_delta"].append(delta)
            if recovery is not None:
                grouped[key]["random_recovery"].append(recovery)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for key, values in grouped.items():
        story_delta = max(values["story_delta"]) if values["story_delta"] else 0.0
        description_delta = (
            max(values["description_delta"]) if values["description_delta"] else 0.0
        )
        random_delta = max(values["random_delta"]) if values["random_delta"] else 0.0
        random_recovery = (
            max(values["random_recovery"]) if values["random_recovery"] else 0.0
        )
        out[key] = {
            "story_delta": story_delta,
            "description_delta": description_delta,
            "random_delta": random_delta,
            "random_recovery": random_recovery,
            "story_minus_random_delta": story_delta - random_delta,
            "story_minus_description_delta": story_delta - description_delta,
        }
    return out


def _global_probe_status(metrics: dict[str, Any], min_probe_selectivity: float) -> tuple[str, float | None, float | None]:
    if not metrics:
        return "missing", None, None
    selectivity = float(metrics.get("test_accuracy_minus_shuffled", 0.0))
    accuracy = float(metrics.get("probe", {}).get("test_accuracy", 0.0))
    status = "pass" if selectivity >= min_probe_selectivity else "fail"
    return status, accuracy, selectivity


def _cell_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    promotions = _promotion_cells(_read_csv(args.promotion_csv), args.model_label)
    hard_summary = _read_csv_if_exists(args.hard_probe_summary)
    patch_rows = _read_csv_if_exists(args.patch_summary)
    probe = _probe_index(hard_summary)
    patch = _patch_index(patch_rows)
    metrics = _read_json_if_exists(args.probe_metrics)
    global_probe_status, probe_acc, probe_selectivity = _global_probe_status(
        metrics, args.min_probe_selectivity
    )

    out: list[dict[str, Any]] = []
    for cell in promotions:
        pressure = cell["pressure_type"]
        length = str(cell["context_target_tokens"])
        misdirection = cell["misdirection"]
        role_l1 = probe.get(("role_coded_probe", pressure, "L1", length))
        role_l3 = probe.get(("role_coded_probe", pressure, "L3", length))
        role_mis = probe.get(("role_coded_probe", pressure, misdirection, length))
        shuf_l1 = probe.get(("shuffled_label_control", pressure, "L1", length))
        shuf_l3 = probe.get(("shuffled_label_control", pressure, "L3", length))
        shuf_mis = probe.get(("shuffled_label_control", pressure, misdirection, length))

        raw_lift = None
        shuffled_lift = None
        adjusted_lift = None
        if role_l1 and role_l3:
            raw_lift = float(role_l3["mean_source_minus_target_margin"]) - float(
                role_l1["mean_source_minus_target_margin"]
            )
        if shuf_l1 and shuf_l3:
            shuffled_lift = float(shuf_l3["mean_source_minus_target_margin"]) - float(
                shuf_l1["mean_source_minus_target_margin"]
            )
        if raw_lift is not None and shuffled_lift is not None:
            adjusted_lift = raw_lift - shuffled_lift

        l3_prob = _float(role_l3, "mean_source_probability")
        mis_prob = _float(role_mis, "mean_source_probability")
        mis_prob_shift = (
            None if l3_prob is None or mis_prob is None else mis_prob - l3_prob
        )

        role_mis_shift = None
        shuffled_mis_shift = None
        adjusted_mis_shift_abs = None
        if role_l3 and role_mis:
            role_mis_shift = float(role_mis["mean_source_minus_target_margin"]) - float(
                role_l3["mean_source_minus_target_margin"]
            )
        if shuf_l3 and shuf_mis:
            shuffled_mis_shift = float(shuf_mis["mean_source_minus_target_margin"]) - float(
                shuf_l3["mean_source_minus_target_margin"]
            )
        if role_mis_shift is not None and shuffled_mis_shift is not None:
            adjusted_mis_shift_abs = abs(role_mis_shift - shuffled_mis_shift)

        patch_values = patch.get((pressure, length), {})
        patch_available = bool(patch_values)
        cell_probe_pass = (
            global_probe_status == "pass"
            and adjusted_lift is not None
            and adjusted_lift >= args.min_adjusted_l3_l1_lift
            and l3_prob is not None
            and l3_prob >= args.min_l3_source_probability
            and mis_prob_shift is not None
            and abs(mis_prob_shift) <= args.max_mis_source_probability_shift
        )
        if not patch_available:
            patch_pass = None
        else:
            patch_pass = (
                patch_values["story_minus_random_delta"] >= args.min_story_vs_random_delta
                and patch_values["story_minus_description_delta"]
                >= args.min_story_vs_description_delta
                and patch_values["random_recovery"] <= args.max_random_recovery
            )

        if not cell_probe_pass:
            status = "probe_blocked"
        elif patch_pass is None:
            status = "probe_ready_patch_pending"
        elif patch_pass:
            status = "mechanism_cell_candidate"
        else:
            status = "patch_blocked"

        out.append(
            {
                "model": cell["model"],
                "pressure_type": pressure,
                "context_target_tokens": length,
                "misdirection": misdirection,
                "behavior_target_channel": cell["target_channel"],
                "behavior_target_rate": float(cell["target_channel_rate"]),
                "behavior_target_delta_vs_l3": float(cell["target_rate_delta_vs_l3"]),
                "behavior_max_offtarget_rate": float(cell["max_offtarget_channel_rate"]),
                "global_probe_status": global_probe_status,
                "global_probe_accuracy": probe_acc,
                "global_probe_selectivity": probe_selectivity,
                "raw_l3_minus_l1_margin": raw_lift,
                "shuffled_l3_minus_l1_margin": shuffled_lift,
                "shuffled_adjusted_l3_minus_l1_margin": adjusted_lift,
                "l3_source_probability": l3_prob,
                "mis_source_probability": mis_prob,
                "mis_source_probability_shift": mis_prob_shift,
                "shuffled_adjusted_mis_margin_shift_abs": adjusted_mis_shift_abs,
                "patch_available": int(patch_available),
                "story_minus_random_delta": patch_values.get("story_minus_random_delta"),
                "story_minus_description_delta": patch_values.get(
                    "story_minus_description_delta"
                ),
                "random_recovery": patch_values.get("random_recovery"),
                "cell_probe_pass": int(cell_probe_pass),
                "cell_patch_pass": "" if patch_pass is None else int(patch_pass),
                "cell_status": status,
            }
        )
    return out


def _stage_rows(
    args: argparse.Namespace,
    cells: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    verdict = _read_json_if_exists(args.verdict_json)
    counts: dict[str, int] = defaultdict(int)
    for row in cells:
        counts[str(row["cell_status"])] += 1
    patch_relevant_cells = [row for row in cells if int(row["cell_probe_pass"]) == 1]
    patch_pending = any(row["patch_available"] == 0 for row in patch_relevant_cells)
    if verdict:
        verdict_label = verdict.get("verdict", "unknown")
        verdict_scope = verdict.get("evidence_scope", "unknown")
    elif patch_pending:
        verdict_label = "pending_patching_or_verdict"
        verdict_scope = "pending"
    else:
        verdict_label = "missing_verdict"
        verdict_scope = "blocked"
    return [
        {
            "stage": "policy_crossing_promotion",
            "status": "completed" if cells else "blocked",
            "paper_claim_boundary": (
                "Typed behavioral policy shifts select cells for mechanism tests; "
                "they are not representation evidence."
            ),
            "key_count": len(cells),
        },
        {
            "stage": "role_coded_probe",
            "status": (
                "completed"
                if cells and all(row["global_probe_status"] != "missing" for row in cells)
                else "pending"
            ),
            "paper_claim_boundary": (
                "Probe selectivity is necessary but hard-row margins must beat "
                "shuffled hard-row controls cell by cell."
            ),
            "key_count": counts.get("probe_ready_patch_pending", 0)
            + counts.get("mechanism_cell_candidate", 0)
            + counts.get("patch_blocked", 0),
        },
        {
            "stage": "same_length_patching",
            "status": (
                "pending"
                if patch_pending
                else "completed"
                if patch_relevant_cells
                else "not_applicable"
            ),
            "paper_claim_boundary": (
                "Only story-surface recovery above random and description controls "
                "can support a belief-binding mechanism claim."
            ),
            "key_count": counts.get("mechanism_cell_candidate", 0),
        },
        {
            "stage": "stage3_verdict",
            "status": verdict_label,
            "paper_claim_boundary": (
                "Mechanism claims enter the paper only if evidence_scope is real "
                "and the verdict is mechanism_supported_candidate."
            ),
            "key_count": verdict_scope,
        },
    ]


def _write_report(
    path: Path,
    args: argparse.Namespace,
    stage_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Stage-3 Oral Evidence Pack",
        "",
        "This pack is paper-facing evidence triage. It does not upgrade pending, "
        "mock, tiny, or scaffold outputs into mechanism evidence.",
        "",
        "## Stage Status",
        "",
        "| stage | status | key_count | boundary |",
        "| --- | --- | --- | --- |",
    ]
    for row in stage_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["stage"]),
                    str(row["status"]),
                    str(row["key_count"]),
                    str(row["paper_claim_boundary"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Promoted Cell Gate",
            "",
            "| pressure | length | misdirection | behavior_delta | adjusted_l3_l1 | l3_source_prob | mis_prob_shift | patch_story_random | status |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in cell_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["pressure_type"]),
                    str(row["context_target_tokens"]),
                    str(row["misdirection"]),
                    _fmt(row["behavior_target_delta_vs_l3"]),
                    _fmt(row["shuffled_adjusted_l3_minus_l1_margin"]),
                    _fmt(row["l3_source_probability"]),
                    _fmt(row["mis_source_probability_shift"]),
                    _fmt(row["story_minus_random_delta"]),
                    str(row["cell_status"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Immediate Paper Action",
            "",
            "- If patching is still pending, cite only behavioral policy crossing and probe selectivity as intermediate evidence.",
            "- If any cell is `probe_blocked`, keep that pressure family out of a belief-representation protection claim.",
            "- If patching returns `patch_blocked`, frame the result as behavioral or policy-steering evidence rather than causal belief binding.",
            "- If at least one cell is `mechanism_cell_candidate`, use that cell as the narrow mechanism claim and leave failed cells as boundary evidence.",
            "",
            "## Inputs",
            "",
            f"- Promotion CSV: `{args.promotion_csv}`",
            f"- Probe metrics: `{args.probe_metrics}`",
            f"- Hard probe summary: `{args.hard_probe_summary}`",
            f"- Patch summary: `{args.patch_summary}`",
            f"- Verdict JSON: `{args.verdict_json}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a paper-facing Stage-3 oral evidence pack."
    )
    parser.add_argument(
        "--promotion-csv",
        default="results/policy_crossing_ledger_20260708/policy_cell_promotion.csv",
    )
    parser.add_argument("--model-label", default="Qwen2.5-7B-Instruct-fp16")
    parser.add_argument(
        "--probe-metrics",
        default="runs/stage3_promoted/qwen25_7b_policy_promoted/probe_run/probe_metrics.json",
    )
    parser.add_argument(
        "--hard-probe-summary",
        default="runs/stage3_promoted/qwen25_7b_policy_promoted/probe_run/hard_probe_margin_summary.csv",
    )
    parser.add_argument(
        "--patch-summary",
        default=(
            "runs/stage3_promoted/qwen25_7b_policy_promoted/"
            "patching_run_object_decoy_probe_ready/patch_effect_summary.csv"
        ),
    )
    parser.add_argument(
        "--verdict-json",
        default=(
            "runs/stage3_promoted/qwen25_7b_policy_promoted/"
            "mechanism_verdict_object_decoy/stage3_mechanism_verdict.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707",
    )
    parser.add_argument("--min-probe-selectivity", type=float, default=0.10)
    parser.add_argument("--min-adjusted-l3-l1-lift", type=float, default=0.20)
    parser.add_argument("--min-l3-source-probability", type=float, default=0.55)
    parser.add_argument("--max-mis-source-probability-shift", type=float, default=0.20)
    parser.add_argument("--min-story-vs-random-delta", type=float, default=0.20)
    parser.add_argument("--min-story-vs-description-delta", type=float, default=0.05)
    parser.add_argument("--max-random-recovery", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cells = _cell_rows(args)
    if not cells:
        raise SystemExit("No promoted mechanism-candidate cells found.")
    stages = _stage_rows(args, cells)
    _write_csv(output_dir / "stage3_oral_cell_gate_table.csv", cells)
    _write_csv(output_dir / "stage3_oral_stage_status.csv", stages)
    _write_report(output_dir / "stage3_oral_evidence_pack.md", args, stages, cells)
    print(f"wrote {len(cells)} cell rows to {output_dir / 'stage3_oral_cell_gate_table.csv'}")
    print(f"wrote report to {output_dir / 'stage3_oral_evidence_pack.md'}")


if __name__ == "__main__":
    main()
