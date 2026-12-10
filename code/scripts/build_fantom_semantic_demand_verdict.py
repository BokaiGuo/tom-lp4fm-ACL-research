#!/usr/bin/env python3
"""Build a cross-model decision for the frozen FANToM semantic-demand control."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_analysis(path: Path, model: str) -> dict[str, Any]:
    analysis = json.loads(path.read_text(encoding="utf-8"))
    pool = analysis["pools"]["inaccessible"]
    if analysis.get("n_sets") != 870 or analysis.get("n_semantic_score_rows") != 10440:
        raise ValueError(f"{model}: incomplete semantic-demand analysis")
    return {
        "model": model,
        "analysis": str(path),
        "analysis_sha256": sha256(path),
        "evidence_tier": analysis["evidence_tier"],
        "n_sets": analysis["n_sets"],
        "n_semantic_score_rows": analysis["n_semantic_score_rows"],
        "inaccessible": pool,
    }


def lower(model: dict[str, Any], contrast: str) -> float:
    return float(model["inaccessible"]["paired_contrasts"][contrast]["ci_low"])


def truth_lower(model: dict[str, Any], truth: str, contrast: str) -> float:
    return float(
        model["inaccessible"]["paired_contrasts_by_claim_truth"][truth][contrast][
            "ci_low"
        ]
    )


def epistemic_truth_errors_positive(model: dict[str, Any]) -> bool:
    families = model["inaccessible"]["families"]
    return all(
        float(families[family]["by_claim_truth"][truth]["ci_low"]) > 0.0
        for family in ("access", "answerability")
        for truth in ("true", "false")
    )


def equivalence(model: dict[str, Any]) -> bool:
    interval = model["inaccessible"]["paired_contrasts"][
        "access_minus_answerability"
    ]
    return float(interval["ci_low"]) >= -0.05 and float(interval["ci_high"]) <= 0.05


def generic_verification_pass(model: dict[str, Any]) -> bool:
    return (
        lower(model, "access_minus_fact") > 0.05
        and lower(model, "answerability_minus_fact") > 0.05
        and epistemic_truth_errors_positive(model)
    )


def access_truth_robust_pass(model: dict[str, Any]) -> bool:
    return all(
        truth_lower(model, truth, "access_minus_fact") > 0.05
        for truth in ("true", "false")
    )


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def formatted_interval(value: dict[str, Any]) -> str:
    return (
        f"{pct(float(value['estimate']))} "
        f"[{pct(float(value['ci_low']))}, {pct(float(value['ci_high']))}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-analysis", required=True)
    parser.add_argument("--llama-analysis", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    models = [
        load_analysis(Path(args.qwen_analysis), "Qwen2.5-7B-Instruct (8-bit)"),
        load_analysis(Path(args.llama_analysis), "Llama-3.2-3B-Instruct (float16)"),
    ]
    model_gate_results = [
        {
            "model": model["model"],
            "generic_verification_rival_weakened": generic_verification_pass(model),
            "epistemic_family_equivalence": equivalence(model),
            "access_minus_fact_above_5pp_overall": (
                lower(model, "access_minus_fact") > 0.05
            ),
            "access_minus_fact_above_5pp_in_each_truth_stratum": (
                access_truth_robust_pass(model)
            ),
        }
        for model in models
    ]
    generic_verification_rival_weakened = all(
        result["generic_verification_rival_weakened"]
        for result in model_gate_results
    )
    epistemic_family_equivalence = all(equivalence(model) for model in models)
    reviewer_polarity_robust_access = all(
        result["access_minus_fact_above_5pp_in_each_truth_stratum"]
        for result in model_gate_results
    )
    access_overall_both_models = all(
        lower(model, "access_minus_fact") > 0.05 for model in models
    )

    if generic_verification_rival_weakened and epistemic_family_equivalence:
        decision = "unified_epistemic_semantic_demand_supported"
    elif access_overall_both_models and reviewer_polarity_robust_access:
        decision = "access_selective_demand_supported_not_epistemic_equivalence"
    elif access_overall_both_models:
        decision = "aggregate_access_difference_not_polarity_robust"
    else:
        decision = "semantic_demand_boundary_no_cross_model_access_law"

    report = {
        "decision": decision,
        "complete": True,
        "models": models,
        "model_gate_results": model_gate_results,
        "frozen_gates": {
            "generic_verification_rival_weakened": generic_verification_rival_weakened,
            "epistemic_family_equivalence": epistemic_family_equivalence,
        },
        "post_hoc_reviewer_gate": {
            "access_minus_fact_above_5pp_in_each_truth_stratum_both_models": (
                reviewer_polarity_robust_access
            )
        },
        "allowed_now": (
            "Report proposition-family and truth-polarity boundaries for the two named "
            "checkpoints; promote a unified semantic-demand claim only when its frozen "
            "gate passes."
        ),
        "forbidden_now": (
            "Do not claim a new phenomenon beyond FANToM illusory ToM, a causal state-"
            "tracking mechanism, human-like ToM, or unrestricted model-family generality."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in models:
        pool = model["inaccessible"]
        families = pool["families"]
        contrasts = pool["paired_contrasts"]
        rows.append(
            "| {model} | {evidence} | {fact} | {access} | {answerability} | "
            "{access_fact} | {answerability_fact} | {access_answerability} |".format(
                model=model["model"],
                evidence=model["evidence_tier"],
                fact=formatted_interval(families["fact"]["error_given_belief_correct"]),
                access=formatted_interval(families["access"]["error_given_belief_correct"]),
                answerability=formatted_interval(
                    families["answerability"]["error_given_belief_correct"]
                ),
                access_fact=formatted_interval(contrasts["access_minus_fact"]),
                answerability_fact=formatted_interval(
                    contrasts["answerability_minus_fact"]
                ),
                access_answerability=formatted_interval(
                    contrasts["access_minus_answerability"]
                ),
            )
        )

    gate_rows = [
        "| {model} | {generic} | {equivalence} | {overall} | {truth} |".format(
            model=result["model"],
            generic=str(result["generic_verification_rival_weakened"]).lower(),
            equivalence=str(result["epistemic_family_equivalence"]).lower(),
            overall=str(result["access_minus_fact_above_5pp_overall"]).lower(),
            truth=str(
                result["access_minus_fact_above_5pp_in_each_truth_stratum"]
            ).lower(),
        )
        for result in model_gate_results
    ]

    markdown = f"""# FANToM semantic-demand cross-model verdict

Date: 2026-10-08  
Decision: `{decision}`

## Frozen-gate outcome

- Generic-verification rival weakened: `{str(generic_verification_rival_weakened).lower()}`
- Epistemic-family equivalence: `{str(epistemic_family_equivalence).lower()}`
- Post-hoc access contrast above 5 pp in both truth strata and both models: `{str(reviewer_polarity_robust_access).lower()}`

| Model | Generic-verification gate | Epistemic equivalence | Access > fact overall | Access > fact in both truth strata |
|---|---:|---:|---:|---:|
{chr(10).join(gate_rows)}

## Inaccessible pool, conditional on frozen belief correctness

| Model | Evidence | Fact error | Access error | Answerability error | Access - fact | Answerability - fact | Access - answerability |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Intervals are 10,000-resample percentile intervals clustered by `conv_id`.
Each model covers 870 question sets and 10,440 semantic-demand score rows.

## Interpretation boundary

The frozen generic-verification rival is weakened only if both epistemic-minus-
fact contrasts have lower bounds above five percentage points in both models,
with positive error lower bounds for access and answerability in both truth
strata. Epistemic-family equivalence requires the entire access-minus-
answerability interval to lie within plus or minus five percentage points in
both models. A failed gate is retained as a scientific boundary, not converted
into a positive claim by a post-hoc aggregate.

Allowed: report the observed proposition-family and truth-polarity boundaries
for these two named checkpoints. Not allowed: a new phenomenon beyond FANToM's
`illusory ToM`, an internal or causal state-tracking mechanism, human-like ToM,
or unrestricted model-family generality.

## Evidence pointers

- Qwen analysis: `{args.qwen_analysis}`
- Llama analysis: `{args.llama_analysis}`
- Machine-readable verdict: `{args.output}`
- Frozen protocol: `docs/research/coling2027_fantom_semantic_demand_protocol_20261008.md`
"""
    output_md.write_text(markdown, encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
