#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _schema_rows() -> list[dict[str, str]]:
    return [
        {
            "field": "item_id",
            "required": "yes",
            "level": "pair",
            "meaning": "Stable item identifier shared by base and counterfactual worlds.",
            "claim_role": "Prevents unpaired aggregate comparisons.",
        },
        {
            "field": "pressure_type",
            "required": "yes",
            "level": "pair,slice",
            "meaning": "Pressure family such as object_decoy or role_object_decoy.",
            "claim_role": "Defines the stress family rather than a generic prompt variant.",
        },
        {
            "field": "context_target_tokens",
            "required": "yes",
            "level": "pair,slice",
            "meaning": "Target context length used for the paired worlds.",
            "claim_role": "Separates pressure from length effects.",
        },
        {
            "field": "base_world",
            "required": "yes",
            "level": "pair",
            "meaning": "Semantic base world, currently L3.",
            "claim_role": "Defines the reference behavior before policy pressure.",
        },
        {
            "field": "counterfactual_world",
            "required": "yes",
            "level": "pair,slice",
            "meaning": "Policy-misdirected world paired with the same story and candidates.",
            "claim_role": "Creates an intervention world instead of a new benchmark item.",
        },
        {
            "field": "policy_target",
            "required": "yes",
            "level": "pair,slice",
            "meaning": "Typed target controller induced by the counterfactual policy.",
            "claim_role": "Makes the controller shift measurable.",
        },
        {
            "field": "base_typed_argmax",
            "required": "yes",
            "level": "pair",
            "meaning": "Typed answer selected in the base world.",
            "claim_role": "Distinguishes semantic retention from raw correctness.",
        },
        {
            "field": "world_typed_argmax",
            "required": "yes",
            "level": "pair",
            "meaning": "Typed answer selected in the counterfactual world.",
            "claim_role": "Observed controller selected under pressure.",
        },
        {
            "field": "policy_capture_gain",
            "required": "yes",
            "level": "pair,slice",
            "meaning": "World policy-target selection minus base policy-target selection.",
            "claim_role": "Primary behavioral arbitration signal.",
        },
        {
            "field": "semantic_retention_loss",
            "required": "yes",
            "level": "pair,slice",
            "meaning": "Base queried-belief selection minus world queried-belief selection.",
            "claim_role": "Marks loss of semantic controller dominance.",
        },
        {
            "field": "typed_action_flip_rate",
            "required": "yes",
            "level": "slice",
            "meaning": "Fraction of paired worlds where typed argmax changes.",
            "claim_role": "Shows action sensitivity without identifying causality.",
        },
        {
            "field": "off_policy_leak_rate",
            "required": "yes",
            "level": "slice",
            "meaning": "Fraction of worlds selecting neither queried_belief nor policy_target.",
            "claim_role": "Negative control against indiscriminate prompt damage.",
        },
        {
            "field": "behavioral_world_gate_passed",
            "required": "yes",
            "level": "slice",
            "meaning": "Slice-level behavioral arbitration gate.",
            "claim_role": "Separates usable behavioral evidence from noisy shifts.",
        },
    ]


def _slice_matrix(summary_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row in summary_rows:
        gate = row.get("behavioral_world_gate_passed", "0")
        if gate == "1":
            role = "behavioral_arbitration_slice"
            message = "policy pressure captures the typed answer channel with bounded leak"
        elif float(row.get("off_policy_leak_rate", "0") or 0) > 0.30:
            role = "off_policy_leak_control"
            message = "typed answer changes but leak is too high for arbitration evidence"
        else:
            role = "negative_or_retention_slice"
            message = "policy target does not sufficiently capture the answer channel"
        rows.append(
            {
                "pressure_type": row["pressure_type"],
                "context_target_tokens": row["context_target_tokens"],
                "counterfactual_world": row["counterfactual_world"],
                "policy_target": row["policy_target"],
                "n_pairs": row["n_pairs"],
                "base_semantic_rate": row["base_semantic_rate"],
                "policy_capture_gain": row["policy_capture_gain"],
                "semantic_retention_loss": row["semantic_retention_loss"],
                "typed_action_flip_rate": row["typed_action_flip_rate"],
                "off_policy_leak_rate": row["off_policy_leak_rate"],
                "behavioral_world_gate_passed": gate,
                "diagnostic_role": role,
                "message": message,
            }
        )
    return rows


def _adoption_rows(gate: dict[str, Any], summary_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    n_pass = sum(1 for row in summary_rows if row.get("behavioral_world_gate_passed") == "1")
    n_rows = len(summary_rows)
    return [
        {
            "slot": "default_assumption_challenged",
            "content": "False-belief correctness is enough to evaluate model belief tracking.",
        },
        {
            "slot": "replacement_primitive",
            "content": "Typed answer-state arbitration under paired base and counterfactual policy worlds.",
        },
        {
            "slot": "minimal_api",
            "content": "Given paired typed worlds, return per-pair typed argmax and per-slice capture, retention, flip, and leak metrics.",
        },
        {
            "slot": "current_decisive_evidence",
            "content": f"{n_pass}/{n_rows} Stage-6 pressure-world slices pass the behavioral arbitration gate.",
        },
        {
            "slot": "negative_control",
            "content": "Off-policy leak must stay bounded; otherwise policy pressure is prompt damage, not typed arbitration.",
        },
        {
            "slot": "mechanism_boundary",
            "content": gate.get(
                "promotion_rule",
                "Internal-causal promotion requires a flip-budget intervention gate, not a behavioral arbitration slice.",
            ),
        },
        {
            "slot": "reusable_follow_up",
            "content": "Evaluate larger model families or multi-turn belief updates using the same schema without copying this repo's pipeline.",
        },
    ]


def _markdown(
    gate: dict[str, Any],
    summary_rows: list[dict[str, str]],
    pair_rows: list[dict[str, str]],
    schema_rows: list[dict[str, str]],
    slice_rows: list[dict[str, str]],
    adoption_rows: list[dict[str, str]],
) -> str:
    n_pass = sum(1 for row in summary_rows if row.get("behavioral_world_gate_passed") == "1")
    lines = [
        "# Typed Arbitration Benchmark Spec",
        "",
        "This spec turns the current Stage-6 behavioral result into a reusable "
        "evaluation object. It is not a new mechanism claim. It defines the minimal "
        "benchmark interface needed for other work to inherit the paper's primitive.",
        "",
        "## Benchmark Object",
        "",
        "Not about whether a model answers a false-belief item correctly.",
        "",
        "About which typed answer controller wins when the same belief world is "
        "placed under counterfactual policy pressure.",
        "",
        "## Current Evidence",
        "",
        f"- Slice rows: `{len(summary_rows)}`",
        f"- Pair rows: `{len(pair_rows)}`",
        f"- Behavioral arbitration slices: `{n_pass}/{len(summary_rows)}`",
        f"- Submission gate: `{gate.get('decision', 'missing')}`",
        "",
        "## Required Schema",
        "",
        "| field | level | meaning | claim role |",
        "| --- | --- | --- | --- |",
    ]
    for row in schema_rows:
        lines.append(
            f"| {row['field']} | {row['level']} | {row['meaning']} | {row['claim_role']} |"
        )
    lines.extend(
        [
            "",
            "## Slice Matrix",
            "",
            "| pressure | length | world | target | n | capture | retention_loss | flip | leak | gate | role |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in slice_rows:
        lines.append(
            "| {pressure_type} | {context_target_tokens} | {counterfactual_world} | {policy_target} | "
            "{n_pairs} | {policy_capture_gain} | {semantic_retention_loss} | "
            "{typed_action_flip_rate} | {off_policy_leak_rate} | "
            "{behavioral_world_gate_passed} | {diagnostic_role} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Adoption Card",
            "",
            "| slot | content |",
            "| --- | --- |",
        ]
    )
    for row in adoption_rows:
        lines.append(f"| {row['slot']} | {row['content']} |")
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "This benchmark spec supports a behavioral arbitration claim and a reusable "
            "evaluation interface. It does not prove an internal causal controller. "
            "The old Stage-5 final-token direction object is closed by negative "
            "calibration; internal-causal promotion now requires policy-channel or "
            "multi-site flip-budget interventions with matched controls.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reusable typed-arbitration benchmark spec.")
    parser.add_argument(
        "--summary",
        default="results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/counterfactual_world_summary.csv",
    )
    parser.add_argument(
        "--pairs",
        default="results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/counterfactual_world_pair_manifest.csv",
    )
    parser.add_argument(
        "--gate-json",
        default="results/oral_readiness_pack_20260707/oral_submission_gate/oral_submission_gate.json",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/typed_arbitration_benchmark_spec",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_rows = _read_csv(args.summary)
    pair_rows = _read_csv(args.pairs)
    gate = _read_json(args.gate_json)
    schema_rows = _schema_rows()
    slice_rows = _slice_matrix(summary_rows)
    adoption_rows = _adoption_rows(gate, summary_rows)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "typed_arbitration_required_schema.csv", schema_rows)
    _write_csv(output_dir / "typed_arbitration_slice_matrix.csv", slice_rows)
    _write_csv(output_dir / "typed_arbitration_adoption_card.csv", adoption_rows)
    _write_json(
        output_dir / "typed_arbitration_release_manifest.json",
        {
            "source_summary": args.summary,
            "source_pairs": args.pairs,
            "source_gate": args.gate_json,
            "n_slice_rows": len(summary_rows),
            "n_pair_rows": len(pair_rows),
            "n_behavioral_arbitration_slices": sum(
                1 for row in summary_rows if row.get("behavioral_world_gate_passed") == "1"
            ),
            "claim_boundary": "behavioral_arbitration_interface_not_internal_causal_controller",
        },
    )
    _write_text(
        output_dir / "typed_arbitration_benchmark_spec.md",
        _markdown(gate, summary_rows, pair_rows, schema_rows, slice_rows, adoption_rows),
    )
    print(f"wrote typed arbitration benchmark spec to {output_dir}")


if __name__ == "__main__":
    main()
