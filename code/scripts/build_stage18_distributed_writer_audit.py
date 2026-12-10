#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    candidate = Path(path)
    if not candidate.exists():
        return []
    with candidate.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _as_float(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "0") or 0.0)


def _as_int(row: dict[str, str], key: str) -> int:
    return int(float(row.get(key, "0") or 0))


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _sites(row: dict[str, str]) -> list[dict[str, str]]:
    raw = row.get("patch_sites_json", "")
    if not raw:
        return []
    return [
        {"layer": str(site["layer"]), "component": str(site["component"])}
        for site in json.loads(raw)
    ]


def _stage16_summaries(run_dir: str | Path) -> dict[tuple[str, str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"], row["arm"]): row
        for row in _read_csv(Path(run_dir) / "stage14_intervention_summary.csv")
    }


def _stage17_summaries(run_dir: str | Path) -> dict[tuple[str, str, str, str], dict[str, str]]:
    return {
        (
            row["candidate_cell_id"],
            row["layer"],
            row.get("component", ""),
            row.get("control_role", ""),
        ): row
        for row in _read_csv(Path(run_dir) / "stage17_component_summary.csv")
    }


def _stage18_summaries(run_dir: str | Path) -> dict[tuple[str, str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["component_bundle"], row["control_role"]): row
        for row in _read_csv(Path(run_dir) / "stage18_distributed_summary.csv")
    }


def _reference_final(
    stage16: dict[tuple[str, str, str], dict[str, str]],
    cell: str,
    row: dict[str, str],
) -> dict[str, str]:
    reference_layer = row.get("reference_layer", "")
    if reference_layer and reference_layer != "best":
        return stage16.get((cell, reference_layer, "final_token_only_policy_patch"), {})
    candidates = [
        stage16.get((cell, site["layer"], "final_token_only_policy_patch"), {})
        for site in _sites(row)
    ]
    candidates = [candidate for candidate in candidates if candidate]
    return max(
        candidates,
        key=lambda candidate: (
            _as_float(candidate, "mean_signed_budget_effect"),
            _as_float(candidate, "expected_argmax_success_rate"),
        ),
        default={},
    )


def _single_component_reference(
    stage17: dict[tuple[str, str, str, str], dict[str, str]],
    cell: str,
    row: dict[str, str],
    min_rows: int,
) -> dict[str, Any]:
    candidates = []
    for site in _sites(row):
        candidate = stage17.get(
            (cell, site["layer"], site["component"], "component_writer_candidate"),
            {},
        )
        if candidate and _as_int(candidate, "n") >= min_rows:
            candidates.append(candidate)
    best = max(
        candidates,
        key=lambda candidate: (
            _as_float(candidate, "mean_signed_budget_effect"),
            _as_float(candidate, "expected_argmax_success_rate"),
        ),
        default={},
    )
    return best


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    stage16 = _stage16_summaries(args.stage16_run_dir)
    stage17 = _stage17_summaries(args.stage17_run_dir)
    stage18 = _stage18_summaries(args.distributed_run_dir)
    keys = sorted(
        {
            (cell, bundle)
            for (cell, bundle, role) in stage18
            if role == "distributed_writer_candidate"
        }
    )
    rows: list[dict[str, Any]] = []
    for cell, bundle in keys:
        candidate = stage18.get((cell, bundle, "distributed_writer_candidate"), {})
        wrong = stage18.get((cell, bundle, "distributed_writer_wrong_channel_control"), {})
        final = _reference_final(stage16, cell, candidate)
        single = _single_component_reference(stage17, cell, candidate, args.min_rows_per_gate)

        candidate_effect = _as_float(candidate, "mean_signed_budget_effect")
        candidate_argmax = _as_float(candidate, "expected_argmax_success_rate")
        candidate_leak = _as_float(candidate, "off_policy_leak_rate")
        wrong_effect = _as_float(wrong, "mean_signed_budget_effect")
        wrong_argmax = _as_float(wrong, "expected_argmax_success_rate")
        final_effect = _as_float(final, "mean_signed_budget_effect")
        final_argmax = _as_float(final, "expected_argmax_success_rate")
        single_effect = _as_float(single, "mean_signed_budget_effect")
        single_argmax = _as_float(single, "expected_argmax_success_rate")
        single_component = single.get("component", "")
        single_layer = single.get("layer", "")

        candidate_n = _as_int(candidate, "n")
        wrong_n = _as_int(wrong, "n")
        final_n = _as_int(final, "n")
        single_n = _as_int(single, "n")
        coverage = int(
            candidate_n >= args.min_rows_per_gate
            and wrong_n >= args.min_rows_per_gate
            and final_n >= args.min_rows_per_gate
        )
        budget_reproduction = int(
            coverage
            and candidate_effect >= args.min_distributed_budget_effect
            and _safe_ratio(candidate_effect, final_effect) >= args.min_distributed_final_budget_ratio
        )
        argmax_reproduction = int(
            coverage
            and candidate_argmax >= args.min_distributed_argmax_success_rate
            and final_argmax - candidate_argmax <= args.max_final_distributed_argmax_gap
        )
        specificity = int(
            coverage
            and candidate_effect >= wrong_effect + args.min_distributed_control_budget_gap
            and candidate_argmax >= wrong_argmax + args.min_distributed_control_argmax_gap
        )
        leak = int(coverage and candidate_leak <= args.max_off_policy_leak)
        single_available = int(single_n >= args.min_rows_per_gate)
        if single_available:
            synergy: int | str = int(
                candidate_effect >= single_effect + args.min_single_component_synergy_gap
                and candidate_argmax >= single_argmax + args.min_single_component_synergy_argmax_gap
            )
        else:
            synergy = ""
        gate_bits = [coverage, budget_reproduction, argmax_reproduction, specificity, leak]
        if synergy != "":
            gate_bits.append(int(synergy))
        rows.append(
            {
                "candidate_cell_id": cell,
                "component_bundle": bundle,
                "reference_layer": candidate.get("reference_layer", ""),
                "evidence_tier": candidate.get("evidence_tier", ""),
                "coverage_gate_passed": coverage,
                "stage16_final_token_only_n": final_n,
                "stage16_final_token_only_budget_effect": final_effect,
                "stage16_final_token_only_argmax_success_rate": final_argmax,
                "distributed_candidate_n": candidate_n,
                "distributed_candidate_budget_effect": candidate_effect,
                "distributed_candidate_argmax_success_rate": candidate_argmax,
                "distributed_candidate_leak_rate": candidate_leak,
                "distributed_wrong_channel_n": wrong_n,
                "distributed_wrong_channel_budget_effect": wrong_effect,
                "distributed_wrong_channel_argmax_success_rate": wrong_argmax,
                "best_single_component_n": single_n,
                "best_single_component_layer": single_layer,
                "best_single_component": single_component,
                "best_single_component_budget_effect": single_effect,
                "best_single_component_argmax_success_rate": single_argmax,
                "distributed_to_final_budget_ratio": _safe_ratio(candidate_effect, final_effect),
                "distributed_to_single_budget_ratio": _safe_ratio(candidate_effect, single_effect),
                "distributed_minus_wrong_channel_budget": candidate_effect - wrong_effect,
                "distributed_minus_single_budget": candidate_effect - single_effect,
                "budget_reproduction_gate_passed": budget_reproduction,
                "argmax_reproduction_gate_passed": argmax_reproduction,
                "specificity_control_gate_passed": specificity,
                "leak_gate_passed": leak,
                "single_component_reference_available": single_available,
                "single_component_synergy_gate_passed": synergy,
                "distributed_writer_gate_passed": int(all(gate_bits)),
            }
        )
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    mode = "mock" if any(
        str(row.get("evidence_tier", "")).startswith("mock") for row in rows
    ) else "real"
    passed = [row for row in rows if int(row["distributed_writer_gate_passed"]) == 1]
    complete = [row for row in rows if int(row["coverage_gate_passed"]) == 1]
    total = len(rows)
    pass_fraction = len(passed) / total if total else 0.0
    complete_fraction = len(complete) / total if total else 0.0
    if mode == "mock":
        decision = "stage18_mock_distributed_audit_passed_not_evidence"
        readiness = "mock_smoke_only"
        paper_action = "use_as_runner_and_audit_wiring_only"
    elif total and pass_fraction >= args.min_generalization_fraction:
        decision = "stage18_distributed_writer_generalized_candidate"
        readiness = "validated_real_distributed_writer_candidate"
        paper_action = "promote_distributed_writer_candidate_with_strict_scope"
    elif passed:
        decision = "stage18_distributed_writer_partial_candidate"
        readiness = "validated_real_distributed_writer_partial"
        paper_action = "use_as_named_distributed_writer_candidate_only"
    elif complete:
        decision = "stage18_distributed_writer_not_found"
        readiness = "validated_real_negative_distributed_writer_audit"
        paper_action = "keep_final_readout_shortcut_boundary_and_pivot_to_later_layer_or_logit_lens_readout"
    else:
        decision = "stage18_distributed_writer_incomplete"
        readiness = "partial_or_smoke_distributed_writer_outputs"
        paper_action = "finish_distributed coverage before mechanism claims"
    best = max(
        rows,
        key=lambda row: (
            row["distributed_writer_gate_passed"],
            row["distributed_to_final_budget_ratio"],
            row["distributed_minus_wrong_channel_budget"],
            row["distributed_candidate_argmax_success_rate"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "mode": mode,
        "n_bundle_rows": total,
        "n_complete_bundle_rows": len(complete),
        "n_distributed_writer_gate_passed_rows": len(passed),
        "distributed_writer_pass_fraction": pass_fraction,
        "complete_fraction": complete_fraction,
        "best_distributed_writer_row": best,
        "stage16_run_dir": args.stage16_run_dir,
        "stage17_run_dir": args.stage17_run_dir,
        "distributed_run_dir": args.distributed_run_dir,
        "thresholds": {
            "min_rows_per_gate": args.min_rows_per_gate,
            "min_distributed_final_budget_ratio": args.min_distributed_final_budget_ratio,
            "max_final_distributed_argmax_gap": args.max_final_distributed_argmax_gap,
            "min_single_component_synergy_gap": args.min_single_component_synergy_gap,
            "min_generalization_fraction": args.min_generalization_fraction,
        },
        "allowed_now": (
            "A passed row supports a named distributed final-token writer candidate: "
            "the bundle reproduces Stage-16 final-token-only movement, beats matched "
            "wrong-channel bundle controls, and, when Stage-17 full single-component "
            "coverage exists, beats the best included single branch."
        ),
        "forbidden_now": (
            "Do not claim broad internal belief control, non-final policy/query "
            "mediation, or model-general mechanism causality from Stage-18. It only "
            "localizes the covered final-readout shortcut writer structure."
        ),
        "paper_action": paper_action,
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-18 Distributed Final-Token Writer Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Bundle rows: `{decision['n_bundle_rows']}`",
        f"- Complete bundle rows: `{decision['n_complete_bundle_rows']}`",
        f"- Distributed-writer gate passed rows: `{decision['n_distributed_writer_gate_passed_rows']}`",
        f"- Pass fraction: `{decision['distributed_writer_pass_fraction']:.3f}`",
        "",
        "## Gate Matrix",
        "",
        "| cell | bundle | final budget | bundle budget | bundle/final | wrong budget | single budget | bundle-single | argmax | writer gate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {component_bundle} | "
            "{stage16_final_token_only_budget_effect:.4f} | "
            "{distributed_candidate_budget_effect:.4f} | "
            "{distributed_to_final_budget_ratio:.3f} | "
            "{distributed_wrong_channel_budget_effect:.4f} | "
            "{best_single_component_budget_effect:.4f} | "
            "{distributed_minus_single_budget:.4f} | "
            "{distributed_candidate_argmax_success_rate:.3f} | "
            "{distributed_writer_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Stage-18 is the fallback if Stage-17 cannot localize a single branch "
            "writer. It tests whether the final-readout shortcut is a distributed "
            "writer over final-token self-attention and MLP outputs across layers -8 "
            "and -4. It is still a final-readout writer audit, not evidence for "
            "non-final policy/query mediation.",
            "",
            "## Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-18 distributed writer outputs.")
    parser.add_argument("--distributed-run-dir", default="runs/stage18_distributed_writer_full_20260710")
    parser.add_argument("--stage16-run-dir", default="runs/stage16_readout_shortcut_generalization_20260710")
    parser.add_argument("--stage17-run-dir", default="runs/stage17_component_writer_full_20260710")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-distributed-budget-effect", type=float, default=0.25)
    parser.add_argument("--min-distributed-final-budget-ratio", type=float, default=0.90)
    parser.add_argument("--min-distributed-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--max-final-distributed-argmax-gap", type=float, default=0.10)
    parser.add_argument("--min-distributed-control-budget-gap", type=float, default=0.25)
    parser.add_argument("--min-distributed-control-argmax-gap", type=float, default=0.05)
    parser.add_argument("--min-single-component-synergy-gap", type=float, default=0.10)
    parser.add_argument("--min-single-component-synergy-argmax-gap", type=float, default=0.00)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.25)
    parser.add_argument("--min-generalization-fraction", type=float, default=0.40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _matrix_rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage18_distributed_writer_matrix.csv", rows)
    _write_json(output_dir / "stage18_distributed_writer_decision.json", decision)
    _write_text(output_dir / "stage18_distributed_writer_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-18 distributed-writer audit to {output_dir}")


if __name__ == "__main__":
    main()
