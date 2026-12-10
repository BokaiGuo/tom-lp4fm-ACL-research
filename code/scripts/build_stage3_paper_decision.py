#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read_csv_if_exists(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json_if_exists(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _mechanism_cells(cells: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in cells if row.get("cell_status") == "mechanism_cell_candidate"]


def _object_probe_ready_cells(cells: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in cells
        if row.get("pressure_type") == "object_decoy"
        and row.get("cell_status")
        in {"probe_ready_patch_pending", "mechanism_cell_candidate", "patch_blocked"}
    ]


def _status_counts(cells: list[dict[str, str]]) -> dict[str, int]:
    return dict(Counter(row.get("cell_status", "unknown") for row in cells))


def decide_paper_branch(
    verdict: dict[str, Any],
    cells: list[dict[str, str]],
) -> dict[str, Any]:
    mechanism_cells = _mechanism_cells(cells)
    object_cells = _object_probe_ready_cells(cells)
    status_counts = _status_counts(cells)
    if not verdict:
        decision = "stage3_pending_patching"
        paper_position = "oral_shaped_pending_causal_gate"
        main_text_action = (
            "Keep behavior and probe evidence in the paper plan, but do not write "
            "a representation-protection mechanism claim."
        )
        allowed_claim = (
            "The current evidence supports typed behavioral pressure effects and "
            "selective hidden-state probe readability; causal patching is pending."
        )
        forbidden_claim = (
            "Do not claim that task descriptions protect belief representations."
        )
    else:
        verdict_label = str(verdict.get("verdict", "unknown"))
        scope = str(verdict.get("evidence_scope", "unknown"))
        if (
            verdict_label == "mechanism_supported_candidate"
            and scope == "real"
            and mechanism_cells
        ):
            decision = "main_text_object_decoy_mechanism"
            paper_position = "mechanism_oral_candidate_narrow_scope"
            main_text_action = (
                "Promote the object-decoy mechanism chain into the main paper, "
                "with role+object cells kept as boundary evidence."
            )
            allowed_claim = (
                "In the promoted object-decoy cells, policy pressure and queried "
                "belief binding are candidate-dissociated, and story-relative "
                "patching is more selective than description/random controls."
            )
            forbidden_claim = (
                "Do not generalize this mechanism claim to role+object pressure or "
                "all Theory-of-Mind failures."
            )
        elif verdict_label == "mechanism_supported_candidate":
            decision = "verdict_cell_mismatch_blocked"
            paper_position = "mechanism_claim_blocked_by_cell_gate"
            main_text_action = (
                "Do not promote the mechanism claim until the oral cell gate marks "
                "at least one cell as mechanism_cell_candidate."
            )
            allowed_claim = (
                "The aggregate verdict looks positive, but the paper-facing cell "
                "gate has not localized a usable main-text cell."
            )
            forbidden_claim = (
                "Do not use an aggregate positive verdict without a cell-level "
                "main-text target."
            )
        elif verdict_label == "policy_steering_only":
            decision = "main_text_policy_steering_boundary"
            paper_position = "strong_behavioral_benchmark_plus_policy_mechanism_boundary"
            main_text_action = (
                "Frame Stage-3 as showing task-policy steering rather than "
                "belief-binding rescue."
            )
            allowed_claim = (
                "High-information descriptions can steer output policy under "
                "pressure, but current patching does not isolate story-level belief "
                "binding as the causal surface."
            )
            forbidden_claim = "Do not call description-dominant patching belief rescue."
        elif verdict_label == "nonspecific_activation_transfer":
            decision = "appendix_nonspecific_patching_boundary"
            paper_position = "behavioral_benchmark_with_negative_causal_control"
            main_text_action = (
                "Keep patching as a negative or appendix control; foreground "
                "behavioral typed failures and probe limits."
            )
            allowed_claim = (
                "Patching effects were not selective enough to support a causal "
                "belief-binding claim."
            )
            forbidden_claim = "Do not interpret nonspecific recovery as mechanism."
        elif verdict_label in {
            "behavioral_or_probe_blocked",
            "mechanism_blocked",
            "blocked_missing_real_evidence",
            "engineering_smoke_only",
            "scaffold_only",
        }:
            decision = "behavioral_benchmark_probe_or_patch_blocked"
            paper_position = "behavioral_oral_candidate_with_mechanism_boundary"
            main_text_action = (
                "Position the paper as a strong typed behavioral benchmark and "
                "probe-negative or patch-negative mechanism boundary."
            )
            allowed_claim = (
                "The experiment identifies where behavior, probe readability, and "
                "causal intervention evidence fail to align."
            )
            forbidden_claim = (
                "Do not claim internal representation protection or causal belief "
                "binding."
            )
        else:
            decision = "unknown_verdict_blocked"
            paper_position = "blocked_until_manual_audit"
            main_text_action = "Manually inspect the verdict before paper promotion."
            allowed_claim = "No new mechanism claim is allowed from an unknown verdict."
            forbidden_claim = "Do not promote unrecognized verdict labels."

    return {
        "decision": decision,
        "paper_position": paper_position,
        "main_text_action": main_text_action,
        "allowed_claim": allowed_claim,
        "forbidden_claim": forbidden_claim,
        "cell_status_counts": status_counts,
        "mechanism_cell_count": len(mechanism_cells),
        "object_probe_ready_or_final_cell_count": len(object_cells),
        "mechanism_cells": [
            {
                "pressure_type": row.get("pressure_type", ""),
                "context_target_tokens": row.get("context_target_tokens", ""),
                "misdirection": row.get("misdirection", ""),
                "cell_status": row.get("cell_status", ""),
                "story_minus_random_delta": row.get("story_minus_random_delta", ""),
                "story_minus_description_delta": row.get(
                    "story_minus_description_delta", ""
                ),
                "random_recovery": row.get("random_recovery", ""),
            }
            for row in mechanism_cells
        ],
    }


def _write_markdown(
    output_dir: Path,
    payload: dict[str, Any],
    verdict: dict[str, Any],
    cells: list[dict[str, str]],
    args: argparse.Namespace,
) -> None:
    verdict_label = verdict.get("verdict", "missing") if verdict else "missing"
    evidence_scope = verdict.get("evidence_scope", "pending") if verdict else "pending"
    lines = [
        "# Stage-3 Paper Decision",
        "",
        "This file translates the guarded Stage-3 verdict into a manuscript action. "
        "It is deliberately stricter than artifact availability: queued, smoke, "
        "mock, or probe-only evidence cannot enter the main mechanism claim.",
        "",
        "## Decision",
        "",
        f"- Decision: `{payload['decision']}`",
        f"- Paper position: `{payload['paper_position']}`",
        f"- Verdict: `{verdict_label}`",
        f"- Evidence scope: `{evidence_scope}`",
        f"- Mechanism cells: `{payload['mechanism_cell_count']}`",
        f"- Object-decoy probe-ready/final cells: `{payload['object_probe_ready_or_final_cell_count']}`",
        "",
        "## Main-Text Action",
        "",
        payload["main_text_action"],
        "",
        "## Allowed Claim",
        "",
        payload["allowed_claim"],
        "",
        "## Forbidden Claim",
        "",
        payload["forbidden_claim"],
        "",
        "## Cell Status Counts",
        "",
        "```json",
        json.dumps(payload["cell_status_counts"], indent=2, sort_keys=True),
        "```",
    ]
    if payload["mechanism_cells"]:
        lines.extend(
            [
                "",
                "## Main Mechanism Cells",
                "",
                "| pressure | length | misdirection | story-random | story-description | random recovery |",
                "| --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for row in payload["mechanism_cells"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["pressure_type"],
                        row["context_target_tokens"],
                        row["misdirection"],
                        row["story_minus_random_delta"],
                        row["story_minus_description_delta"],
                        row["random_recovery"],
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Inputs",
            "",
            f"- Verdict JSON: `{args.verdict_json}`",
            f"- Cell gate CSV: `{args.cell_gate_csv}`",
            f"- Stage status CSV: `{args.stage_status_csv}`",
            "",
        ]
    )
    (output_dir / "stage3_paper_decision.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    snippets = [
        "# Stage-3 Main-Text Snippets",
        "",
        "Use these only if they match the decision above.",
        "",
        "## Safe Current Sentence",
        "",
        payload["allowed_claim"],
        "",
        "## Must Not Say",
        "",
        payload["forbidden_claim"],
        "",
    ]
    if payload["decision"] == "main_text_object_decoy_mechanism":
        snippets.extend(
            [
                "## Mechanism-Positive Abstract Sentence",
                "",
                (
                    "In the object-decoy cells that pass our behavioral and probe "
                    "gates, same-length activation patching localizes recovery to "
                    "story-relative binding surfaces rather than description-only "
                    "or random-token controls."
                ),
                "",
                "## Figure 1C Caption",
                "",
                (
                    "Same-length L3-to-L1 patching on promoted object-decoy rows "
                    "shows selective recovery from story/binding surfaces, while "
                    "description and random-token controls remain bounded."
                ),
                "",
            ]
        )
    else:
        snippets.extend(
            [
                "## Mechanism-Boundary Abstract Sentence",
                "",
                (
                    "The Stage-3 intervention gate prevents us from interpreting "
                    "behavioral recovery or probe readability alone as causal "
                    "belief-representation protection."
                ),
                "",
                "## Figure 1C Caption",
                "",
                (
                    "The causal gate is pending or negative; mechanism claims are "
                    "therefore withheld or reframed according to the patching "
                    "selectivity controls."
                ),
                "",
            ]
        )
    (output_dir / "stage3_main_text_snippets.md").write_text(
        "\n".join(snippets), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Stage-3 paper-position decision from verdict and cell gates."
    )
    parser.add_argument(
        "--verdict-json",
        default=(
            "runs/stage3_promoted/qwen25_7b_policy_promoted/"
            "mechanism_verdict_object_decoy/stage3_mechanism_verdict.json"
        ),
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
        "--output-dir",
        default="results/oral_readiness_pack_20260707",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    verdict = _read_json_if_exists(args.verdict_json)
    cells = _read_csv_if_exists(args.cell_gate_csv)
    if not cells:
        raise SystemExit("No Stage-3 cell gate rows found.")
    payload = decide_paper_branch(verdict, cells)
    payload["inputs"] = {
        "verdict_json": args.verdict_json,
        "cell_gate_csv": args.cell_gate_csv,
        "stage_status_csv": args.stage_status_csv,
    }
    (output_dir / "stage3_paper_decision.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir, payload, verdict, cells, args)
    print(f"decision: {payload['decision']}")
    print(f"paper_position: {payload['paper_position']}")
    print(f"wrote report to {output_dir / 'stage3_paper_decision.md'}")


if __name__ == "__main__":
    main()
