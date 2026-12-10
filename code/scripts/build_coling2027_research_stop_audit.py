#!/usr/bin/env python3
"""Build a research-only stop audit without opening manuscript/package artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ACTION_STATUS = ROOT / "results/coling2027/transfer_action_closure_20260930/action_status.csv"
CLAIMS = ROOT / "results/coling2027/claim_evidence_matrix_20260930/claim_evidence_decision.json"
STAGE75 = ROOT / "results/coling2027/stage75_wrong_source_margin_20261001/stage75_decision.json"
STAGE76 = ROOT / "results/coling2027/stage76_world_concentration_20261001/stage76_decision.json"
STAGE77 = ROOT / "results/coling2027/stage77_greedy_generation_20261001/stage77_decision.json"
OUT = ROOT / "results/coling2027/research_stop_audit_20261001"
DOC = ROOT / "docs/research/coling2027_research_stop_audit_20261001.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if "paper" in OUT.parts or "paper" in DOC.parts:
        raise ValueError("research stop audit must remain outside manuscript directories")
    actions = {row["review_item"]: row for row in read_csv(ACTION_STATUS)}
    claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    stage75 = json.loads(STAGE75.read_text(encoding="utf-8"))
    stage76 = json.loads(STAGE76.read_text(encoding="utf-8"))
    stage77 = json.loads(STAGE77.read_text(encoding="utf-8"))
    expected = {f"R{i}" for i in range(1, 16)}
    if set(actions) != expected:
        raise ValueError("transfer-action registry must contain exactly R1--R15")

    science_rows = []
    for item in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R11"):
        row = actions[item]
        closed = row["status"] in {"research_complete", "research_complete_bounded"}
        science_rows.append(
            {
                "review_item": item,
                "request": row["request"],
                "research_status": row["status"],
                "closed_for_bounded_claim_tier": closed,
                "evidence": row["evidence"],
                "boundary": row["decision_boundary"],
            }
        )

    nonexperiment_rows = []
    for item in ("R8", "R9", "R10", "R12"):
        row = actions[item]
        nonexperiment_rows.append(
            {
                "review_item": item,
                "request": row["request"],
                "status": row["status"],
                "why_no_new_experiment": row["decision_boundary"],
            }
        )

    all_science_closed = all(bool(row["closed_for_bounded_claim_tier"]) for row in science_rows)
    robustness_closed = (
        claims.get("complete")
        and stage75.get("complete")
        and len(stage75.get("positive_margin_replication_profiles", [])) == 7
        and stage76.get("complete")
        and len(stage76.get("profiles_passing_all_loo_positive", [])) == 7
    )
    generation_interface_closed = (
        stage77.get("complete")
        and stage77.get("figure_review_complete")
        and stage77.get("decision")
        == "stage77_greedy_generation_interface_agreement_only_validated"
        and stage77.get("mapping_gate_pass")
        and stage77.get("agreement_gate_pass")
        and not stage77.get("positive_topology_gate_pass")
        and not stage77.get("strong_interface_robustness_pass")
    )
    if not all_science_closed or not robustness_closed or not generation_interface_closed:
        raise SystemExit("research-side transfer evidence is not closed")

    OUT.mkdir(parents=True, exist_ok=True)
    science_path = OUT / "scientific_action_status.csv"
    nonexperiment_path = OUT / "nonexperiment_action_status.csv"
    write_csv(science_path, science_rows)
    write_csv(nonexperiment_path, nonexperiment_rows)

    decision = {
        "decision": "bounded_coling_research_program_complete_stop_new_experiments",
        "complete": True,
        "research_complete_for_bounded_claim_tier": True,
        "remaining_scientific_blocker": None,
        "new_gpu_inference_authorized": False,
        "reason_no_more_models": (
            "The measurement result already has named independent-architecture replication, "
            "and Stage 77 directly tests the ordinary greedy-generation interface. Its split "
            "topology result is a substantive boundary: description order transfers, whereas "
            "negation/evidence does not. Another opportunistic checkpoint would not establish "
            "population-level generality or change the claim tier."
        ),
        "closed_review_items": [row["review_item"] for row in science_rows],
        "nonexperiment_review_items": [row["review_item"] for row in nonexperiment_rows],
        "stage75_positive_margin_profiles": stage75["positive_margin_replication_profiles"],
        "stage76_all_loo_positive_profiles": stage76["profiles_passing_all_loo_positive"],
        "stage77_generation_decision": stage77["decision"],
        "normal_generation_interface_agreement_validated": True,
        "generation_topology_transport": "split_not_universal",
        "human_annotation_started": False,
        "human_annotation_boundary": (
            "No manipulation-purity or primitive-level claim is made; stimuli remain controlled "
            "construction packages, so a rushed human study is not required for the bounded tier."
        ),
        "paper_modified_or_inspected": False,
        "submission_package_created_inspected_or_modified": False,
        "remaining_end_to_end_work": (
            "Reader-facing manuscript integration and submission work remain outside the current "
            "authorized scope."
        ),
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (ACTION_STATUS, CLAIMS, STAGE75, STAGE76, STAGE77)
        },
        "output_sha256": {
            science_path.name: sha256(science_path),
            nonexperiment_path.name: sha256(nonexperiment_path),
        },
    }
    decision_path = OUT / "research_stop_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# COLING research-only stopping audit",
        "",
        "## Decision",
        "",
        "The bounded research program is complete. No additional opportunistic checkpoint or "
        "activation experiment is scientifically authorized. The manuscript and submission "
        "package were not opened, inspected, compiled, or modified.",
        "",
        "## Closed scientific review items",
        "",
        "| Item | Status | Evidence boundary |",
        "|---|---|---|",
    ]
    for row in science_rows:
        lines.append(
            f"| {row['review_item']} | {row['research_status']} | {row['boundary']} |"
        )
    lines.extend(
        [
            "",
            "## Final robustness rivals",
            "",
            "Stage 75 excludes exact or near ties as a complete explanation at the frozen 1.5x "
            "odds margin. Stage 76 excludes dependence on any single crossed world in all seven "
            "named profiles. Support remains profile- and world-concentration-sensitive, so no "
            "pooled prevalence or universal model-family claim is licensed.",
            "",
            "## Ordinary generation interface",
            "",
            "Stage 77 validates strict answer mapping and above-chance agreement between short "
            "greedy generation and complete-sequence typed argmax. Topology transport is split, "
            "not universal: description order remains positive, reference form remains unresolved, "
            "and the frozen positive negation/evidence prediction fails. This is behavioral "
            "interface evidence, not evidence of an internal causal source mechanism.",
            "",
            "## Stop boundary",
            "",
            "Further opportunistic model accumulation cannot upgrade these named-checkpoint "
            "results to a population claim, and further opportunistic generation expansion is not "
            "warranted after the Stage 77 discriminator. Human linguistic annotation is not "
            "started; instead the claim remains bounded to controlled construction packages. All "
            "remaining R8--R10/R12 work is reader-facing integration rather than missing "
            "experimental evidence.",
        ]
    )
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    decision["output_sha256"][str(DOC.relative_to(ROOT))] = sha256(DOC)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
