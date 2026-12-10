#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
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
                seen.add(key)
                fields.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(value: str | None, default: float = 0.0) -> float:
    if value in ("", None):
        return default
    return float(value)


def _surface_family(surface: str) -> str:
    if surface in STORY_SURFACES:
        return "story_binding"
    if surface in DESCRIPTION_SURFACES:
        return "description"
    if surface in RANDOM_SURFACES:
        return "random_control"
    return "other_control"


def build_panel_a_policy_gate(
    promotion_rows: list[dict[str, str]],
    model_label: str,
) -> list[dict[str, Any]]:
    rows = [row for row in promotion_rows if row.get("model") == model_label]
    out = []
    for row in rows:
        out.append(
            {
                "panel": "A_policy_crossing_gate",
                "evidence_tier": "validated_behavior",
                "model": row["model"],
                "pressure_type": row["pressure_type"],
                "context_target_tokens": row["context_target_tokens"],
                "misdirection": row["misdirection"],
                "target_channel": row["target_channel"],
                "target_channel_rate": row["target_channel_rate"],
                "target_rate_delta_vs_l3": row["target_rate_delta_vs_l3"],
                "max_offtarget_channel_rate": row["max_offtarget_channel_rate"],
                "promotion_decision": row["promotion_decision"],
                "claim_boundary": (
                    "Behavioral policy shift only; eligible cells still require "
                    "probe and patching gates."
                ),
            }
        )
    return out


def build_panel_b_probe_gate(cell_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for row in cell_rows:
        out.append(
            {
                "panel": "B_probe_gate",
                "evidence_tier": "validated_hidden_state_probe",
                "model": row["model"],
                "pressure_type": row["pressure_type"],
                "context_target_tokens": row["context_target_tokens"],
                "misdirection": row["misdirection"],
                "behavior_target_delta_vs_l3": row["behavior_target_delta_vs_l3"],
                "global_probe_selectivity": row["global_probe_selectivity"],
                "shuffled_adjusted_l3_minus_l1_margin": row[
                    "shuffled_adjusted_l3_minus_l1_margin"
                ],
                "l3_source_probability": row["l3_source_probability"],
                "mis_source_probability_shift": row["mis_source_probability_shift"],
                "cell_status": row["cell_status"],
                "claim_boundary": (
                    "Probe readability is necessary but not causal mechanism "
                    "evidence."
                ),
            }
        )
    return out


def build_panel_c_patching(
    patch_rows: list[dict[str, str]],
    cell_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if not patch_rows:
        pending_cells = [
            row
            for row in cell_rows
            if row.get("cell_status") == "probe_ready_patch_pending"
        ]
        out = []
        for row in pending_cells:
            for family in ("story_binding", "description", "random_control"):
                out.append(
                    {
                        "panel": "C_patching_selectivity",
                        "evidence_tier": "pending_patching",
                        "model": row["model"],
                        "pressure_type": row["pressure_type"],
                        "context_target_tokens": row["context_target_tokens"],
                        "misdirection": row["misdirection"],
                        "surface": "",
                        "surface_family": family,
                        "layer": "",
                        "n": "",
                        "mean_patch_delta_vs_corrupt": "",
                        "mean_recovery_fraction": "",
                        "cell_status": row["cell_status"],
                        "claim_boundary": (
                            "Patching output missing; no causal mechanism claim "
                            "is allowed."
                        ),
                    }
                )
        return out

    out = []
    for row in patch_rows:
        out.append(
            {
                "panel": "C_patching_selectivity",
                "evidence_tier": "causal_patching_candidate",
                "model": "",
                "pressure_type": row["pressure_type"],
                "context_target_tokens": row["context_target_tokens"],
                "misdirection": "",
                "surface": row["surface"],
                "surface_family": _surface_family(row["surface"]),
                "layer": row["layer"],
                "n": row["n"],
                "mean_patch_delta_vs_corrupt": row["mean_patch_delta_vs_corrupt"],
                "mean_recovery_fraction": row["mean_recovery_fraction"],
                "cell_status": "",
                "claim_boundary": (
                    "Use for mechanism only if story_binding beats description "
                    "and random controls in the filtered verdict."
                ),
            }
        )
    return out


def build_panel_d_decision(
    stage_rows: list[dict[str, str]],
    paper_decision: dict[str, Any],
) -> list[dict[str, Any]]:
    out = []
    decision = paper_decision.get("decision", "missing")
    paper_position = paper_decision.get("paper_position", "missing")
    out.append(
        {
            "panel": "D_claim_ladder_decision",
            "row_type": "paper_decision",
            "stage": "paper_branch",
            "status": decision,
            "key_count": paper_decision.get("mechanism_cell_count", ""),
            "paper_position": paper_position,
            "claim_boundary": paper_decision.get("forbidden_claim", ""),
        }
    )
    for row in stage_rows:
        out.append(
            {
                "panel": "D_claim_ladder_decision",
                "row_type": "stage_status",
                "stage": row["stage"],
                "status": row["status"],
                "key_count": row["key_count"],
                "paper_position": paper_position,
                "claim_boundary": row["paper_claim_boundary"],
            }
        )
    return out


def _source_manifest(paths: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for name, value in paths.items():
        path = Path(value)
        rows.append(
            {
                "source_name": name,
                "path": value,
                "exists": int(path.exists()),
                "size_bytes": path.stat().st_size if path.exists() else "",
            }
        )
    return rows


def _write_report(
    output_dir: Path,
    panel_a: list[dict[str, Any]],
    panel_b: list[dict[str, Any]],
    panel_c: list[dict[str, Any]],
    panel_d: list[dict[str, Any]],
    paper_decision: dict[str, Any],
) -> None:
    counts = {
        "panel_a_rows": len(panel_a),
        "panel_b_rows": len(panel_b),
        "panel_c_rows": len(panel_c),
        "panel_d_rows": len(panel_d),
        "panel_c_evidence_tiers": dict(
            Counter(str(row["evidence_tier"]) for row in panel_c)
        ),
    }
    lines = [
        "# Figure 1 Data Pack Report",
        "",
        "This is the single data entry point for the proposed four-panel main "
        "figure. It separates behavioral, probe, patching, and manuscript "
        "decision evidence instead of letting a figure silently merge evidence "
        "tiers.",
        "",
        "## Current Decision",
        "",
        f"- Decision: `{paper_decision.get('decision', 'missing')}`",
        f"- Paper position: `{paper_decision.get('paper_position', 'missing')}`",
        f"- Mechanism cells: `{paper_decision.get('mechanism_cell_count', 0)}`",
        "",
        "## Row Counts",
        "",
        "```json",
        json.dumps(counts, indent=2, sort_keys=True),
        "```",
        "",
        "## Panel Files",
        "",
        "- `figure1_panel_a_policy_gate.csv`: validated behavioral policy crossing.",
        "- `figure1_panel_b_probe_gate.csv`: hidden-state probe and cell triage.",
        "- `figure1_panel_c_patching_selectivity.csv`: patching selectivity or explicit pending rows.",
        "- `figure1_panel_d_claim_decision.csv`: stage status plus paper branch decision.",
        "- `figure1_source_manifest.csv`: source artifact existence and sizes.",
        "",
        "## Claim Boundary",
        "",
        "Panel C must show real patching selectivity before any "
        "representation-protection mechanism claim enters the main text.",
        "",
    ]
    (output_dir / "figure1_data_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the PSB oral Figure 1 data pack."
    )
    parser.add_argument(
        "--promotion-csv",
        default="results/policy_crossing_ledger_20260708/policy_cell_promotion.csv",
    )
    parser.add_argument(
        "--cell-gate-csv",
        default="results/oral_readiness_pack_20260707/stage3_oral_cell_gate_table.csv",
    )
    parser.add_argument(
        "--stage-status-csv",
        default="results/oral_readiness_pack_20260707/stage3_oral_stage_status.csv",
    )
    parser.add_argument(
        "--paper-decision-json",
        default="results/oral_readiness_pack_20260707/stage3_paper_decision.json",
    )
    parser.add_argument(
        "--patch-summary",
        default=(
            "runs/stage3_promoted/qwen25_7b_policy_promoted/"
            "patching_run_object_decoy_probe_ready/patch_effect_summary.csv"
        ),
    )
    parser.add_argument("--model-label", default="Qwen2.5-7B-Instruct-fp16")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/figure1_data",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    promotion_rows = _read_csv(args.promotion_csv)
    cell_rows = _read_csv(args.cell_gate_csv)
    stage_rows = _read_csv(args.stage_status_csv)
    patch_rows = _read_csv_if_exists(args.patch_summary)
    paper_decision = _read_json_if_exists(args.paper_decision_json)
    panel_a = build_panel_a_policy_gate(promotion_rows, args.model_label)
    panel_b = build_panel_b_probe_gate(cell_rows)
    panel_c = build_panel_c_patching(patch_rows, cell_rows)
    panel_d = build_panel_d_decision(stage_rows, paper_decision)
    _write_csv(output_dir / "figure1_panel_a_policy_gate.csv", panel_a)
    _write_csv(output_dir / "figure1_panel_b_probe_gate.csv", panel_b)
    _write_csv(output_dir / "figure1_panel_c_patching_selectivity.csv", panel_c)
    _write_csv(output_dir / "figure1_panel_d_claim_decision.csv", panel_d)
    _write_csv(
        output_dir / "figure1_source_manifest.csv",
        _source_manifest(
            {
                "promotion_csv": args.promotion_csv,
                "cell_gate_csv": args.cell_gate_csv,
                "stage_status_csv": args.stage_status_csv,
                "paper_decision_json": args.paper_decision_json,
                "patch_summary": args.patch_summary,
            }
        ),
    )
    _write_report(output_dir, panel_a, panel_b, panel_c, panel_d, paper_decision)
    print(f"wrote Figure 1 data pack to {output_dir}")
    print(f"panel_c_rows={len(panel_c)}")


if __name__ == "__main__":
    main()
