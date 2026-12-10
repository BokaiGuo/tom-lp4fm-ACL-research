#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _maybe_json(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    return _read_json(candidate) if candidate.exists() else {}


def _maybe_csv(path: str | Path) -> list[dict[str, str]]:
    candidate = Path(path)
    return _read_csv(candidate) if candidate.exists() else []


def _best_real_signal(summary_rows: list[dict[str, str]]) -> dict[str, Any]:
    if not summary_rows:
        return {}
    rows = sorted(
        summary_rows,
        key=lambda row: (
            float(row.get("expected_argmax_success_rate", "0") or 0),
            float(row.get("mean_signed_budget_effect", "0") or 0),
        ),
        reverse=True,
    )
    top = rows[0]
    return {
        "candidate_cell_id": top.get("candidate_cell_id", ""),
        "arm": top.get("arm", ""),
        "layer": top.get("layer", ""),
        "n": int(float(top.get("n", "0") or 0)),
        "mean_signed_budget_effect": float(top.get("mean_signed_budget_effect", "0") or 0),
        "expected_argmax_success_rate": float(
            top.get("expected_argmax_success_rate", "0") or 0
        ),
        "off_policy_leak_rate": float(top.get("off_policy_leak_rate", "0") or 0),
    }


def _audit_rows(
    preflight: dict[str, Any],
    mock_decision: dict[str, Any],
    real_decision: dict[str, Any],
    best_real: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "surface": "execution_plan",
            "status": preflight.get("decision", "missing"),
            "evidence_tier": preflight.get("readiness", "missing"),
            "key_number": preflight.get("n_execution_rows", "NA"),
            "allowed_claim": "Stage-14 source/target/surface/layer jobs are compiled.",
            "forbidden_claim": "Compiled jobs are intervention evidence.",
            "next_action": "Run non-final policy/query surfaces at causal-path-valid layers such as -8 and -4.",
        },
        {
            "surface": "mock_runner",
            "status": mock_decision.get("decision", "missing"),
            "evidence_tier": mock_decision.get("readiness", "missing"),
            "key_number": mock_decision.get("n_effect_rows", "NA"),
            "allowed_claim": "Runner and evaluator wiring can process the full Stage-14 plan.",
            "forbidden_claim": "Mock gates are mechanism evidence.",
            "next_action": "Use only as CI/smoke validation.",
        },
        {
            "surface": "real_runner_smoke",
            "status": real_decision.get("decision", "missing"),
            "evidence_tier": real_decision.get("readiness", "missing"),
            "key_number": real_decision.get("n_effect_rows", "NA"),
            "allowed_claim": "The real 7B hidden-state patching path runs for the covered rows.",
            "forbidden_claim": "The 7-row smoke promotes policy-channel or multi-site causality.",
            "next_action": "Run full per-cell arms with enough rows for coverage and controls.",
        },
        {
            "surface": "best_real_smoke_signal",
            "status": "diagnostic_only" if best_real else "missing",
            "evidence_tier": "real_smoke_not_promoted" if best_real else "missing",
            "key_number": best_real.get("mean_signed_budget_effect", "NA"),
            "allowed_claim": (
                f"Best smoke signal: {best_real.get('arm', 'NA')} at layer "
                f"{best_real.get('layer', 'NA')} on {best_real.get('candidate_cell_id', 'NA')}."
            ),
            "forbidden_claim": "A single-row effect is a passed Stage-14 gate.",
            "next_action": "Repeat this arm over all rows and compare against random and mismatched controls.",
        },
    ]


def _decision(
    preflight: dict[str, Any],
    mock_decision: dict[str, Any],
    real_decision: dict[str, Any],
    best_real: dict[str, Any],
) -> dict[str, Any]:
    plan_ready = preflight.get("decision") == "stage14_execution_plan_ready"
    mock_ready = mock_decision.get("decision") == "stage14_mock_runner_and_evaluator_passed_not_evidence"
    real_ran = real_decision.get("mode") == "real" and int(real_decision.get("n_effect_rows", 0)) > 0
    return {
        "decision": (
            "stage14_runner_ready_with_real_smoke_not_promoted"
            if plan_ready and mock_ready and real_ran
            else "stage14_runner_readiness_incomplete"
        ),
        "readiness": "runner_ready_real_smoke_not_paper_evidence",
        "n_execution_rows": preflight.get("n_execution_rows", 0),
        "n_causal_path_warnings": preflight.get("n_causal_path_warnings", 0),
        "n_mock_effect_rows": mock_decision.get("n_effect_rows", 0),
        "n_real_smoke_effect_rows": real_decision.get("n_effect_rows", 0),
        "n_real_smoke_passed_gate_rows": real_decision.get("n_passed_gate_rows", 0),
        "best_real_smoke_signal": best_real,
        "paper_action": "run_full_stage14_before_internal_causal_claim",
        "allowed_now": "Use as runner/evaluator readiness and real-path smoke evidence.",
        "forbidden_now": "Do not claim policy-channel mediation or multi-site controller causality.",
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-14 Runner Readiness Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Causal-path warnings: `{decision['n_causal_path_warnings']}`",
        f"- Mock effect rows: `{decision['n_mock_effect_rows']}`",
        f"- Real smoke effect rows: `{decision['n_real_smoke_effect_rows']}`",
        f"- Real smoke passed gate rows: `{decision['n_real_smoke_passed_gate_rows']}`",
        "",
        "## Audit Matrix",
        "",
        "| surface | status | tier | key number | allowed | forbidden | next |",
        "| --- | --- | --- | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {surface} | {status} | {evidence_tier} | {key_number} | {allowed_claim} | "
            "{forbidden_claim} | {next_action} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Execution Constraint",
            "",
            "Non-final surfaces such as `description_last` and `query_binding` should not "
            "be interpreted at the final layer, because they have no future attention "
            "path to the next-token readout. Stage-14 full runs should prioritize "
            "`-8` and `-4` for policy/query surfaces, and reserve `-1` for "
            "`final_token` or explicitly marked multi-site diagnostics.",
            "",
            "## Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
            "## Sources",
            "",
            f"- Preflight: `{args.preflight_json}`",
            f"- Mock decision: `{args.mock_decision_json}`",
            f"- Real smoke decision: `{args.real_smoke_decision_json}`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-14 runner readiness audit.")
    parser.add_argument(
        "--preflight-json",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_execution_preflight.json"
        ),
    )
    parser.add_argument(
        "--mock-decision-json",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "mock_runner_smoke/stage14_intervention_decision.json"
        ),
    )
    parser.add_argument(
        "--real-smoke-decision-json",
        default="runs/stage14_flip_budget_intervention_real_smoke_layer8_7arms_20260709/stage14_intervention_decision.json",
    )
    parser.add_argument(
        "--real-smoke-summary-csv",
        default="runs/stage14_flip_budget_intervention_real_smoke_layer8_7arms_20260709/stage14_intervention_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preflight = _maybe_json(args.preflight_json)
    mock_decision = _maybe_json(args.mock_decision_json)
    real_decision = _maybe_json(args.real_smoke_decision_json)
    best_real = _best_real_signal(_maybe_csv(args.real_smoke_summary_csv))
    rows = _audit_rows(preflight, mock_decision, real_decision, best_real)
    decision = _decision(preflight, mock_decision, real_decision, best_real)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage14_runner_readiness_matrix.csv", rows)
    _write_json(output_dir / "stage14_runner_readiness_decision.json", decision)
    _write_text(output_dir / "stage14_runner_readiness_audit.md", _markdown(decision, rows, args))
    print(f"wrote Stage-14 runner readiness audit to {output_dir}")


if __name__ == "__main__":
    main()
