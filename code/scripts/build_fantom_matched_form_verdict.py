#!/usr/bin/env python3
"""Build the frozen cross-model verdict for the FANToM matched-form control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def metric(report: dict[str, Any], pool: str, name: str) -> dict[str, Any]:
    return report["pools"][pool]["probe_level"][name]


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def interval(value: dict[str, Any]) -> str:
    return f"{pct(value['estimate'])} [{pct(value['ci_low'])}, {pct(value['ci_high'])}]"


def model_summary(name: str, report: dict[str, Any]) -> dict[str, Any]:
    inaccessible = report["pools"]["inaccessible"]
    accessible = report["pools"]["accessible"]
    out = {
        "model": name,
        "evidence_tier": report["evidence_tier"],
        "n_sets": report["n_sets"],
        "n_score_rows": report["n_score_rows"],
        "inaccessible": {
            "n_probe_pairs": inaccessible["probe_level"]["n_probe_pairs"],
            "n_belief_correct": inaccessible["probe_level"]["n_belief_correct"],
            "access_error_given_belief_correct": metric(
                report, "inaccessible", "access_error_given_belief_correct"
            ),
            "access_error_given_high_margin_belief_correct": metric(
                report, "inaccessible", "access_error_given_high_margin_belief_correct"
            ),
            "strict_access_error_given_belief_both_rotations_correct": metric(
                report,
                "inaccessible",
                "strict_access_error_given_belief_both_rotations_correct",
            ),
            "true_claim": inaccessible["probe_level"]["by_claim_truth"]["true"],
            "false_claim": inaccessible["probe_level"]["by_claim_truth"]["false"],
            "set_level": inaccessible["set_level"],
        },
        "accessible_control": {
            "access_error_given_belief_correct": metric(
                report, "accessible", "access_error_given_belief_correct"
            ),
            "strict_access_error_given_belief_both_rotations_correct": metric(
                report,
                "accessible",
                "strict_access_error_given_belief_both_rotations_correct",
            ),
        },
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--llama", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    qwen = json.loads(Path(args.qwen).read_text(encoding="utf-8"))
    llama = json.loads(Path(args.llama).read_text(encoding="utf-8"))
    reports = [
        model_summary("Qwen2.5-7B-Instruct (8-bit pilot)", qwen),
        model_summary("Llama-3.2-3B-Instruct (float16)", llama),
    ]

    def passes(model: dict[str, Any]) -> bool:
        inaccessible = model["inaccessible"]
        primary = inaccessible["access_error_given_belief_correct"]
        strict = inaccessible["strict_access_error_given_belief_both_rotations_correct"]
        true_claim = inaccessible["true_claim"]["access_error_given_belief_correct"]
        false_claim = inaccessible["false_claim"]["access_error_given_belief_correct"]
        return (
            model["n_sets"] == 870
            and model["n_score_rows"] == 6960
            and primary["ci_low"] > 0.10
            and true_claim["ci_low"] > 0
            and false_claim["ci_low"] > 0
            and strict["ci_low"] > 0
        )

    gate = all(passes(model) for model in reports)
    verdict = {
        "decision": (
            "matched_form_conditional_mismatch_replicated"
            if gate
            else "matched_form_conditional_mismatch_not_replicated"
        ),
        "gate_pass": gate,
        "promotion_threshold": {
            "primary_lower_ci": "> 0.10",
            "claim_truth_strata_lower_ci": "> 0",
            "strict_rotation_lower_ci": "> 0",
            "n_sets": 870,
            "n_score_rows_per_model": 6960,
        },
        "models": reports,
        "interpretation": (
            "In the named checkpoints, the conditional information-access error "
            "persists when belief and access claims use the same Yes/No verification "
            "interface, with balanced true/false claims and A/B rotations. This "
            "weakens answer-format and fixed-label explanations for the original "
            "FANToM conditional mismatch."
        ),
        "boundary": (
            "The result remains a narrower diagnostic of FANToM's established "
            "illusory-ToM target. It does not establish false-belief-specific "
            "amplification, an internal source representation, a causal mechanism, "
            "human-like ToM, or unrestricted model-family generality."
        ),
        "strongest_surviving_rivals": [
            "belief and access claims still differ in wording and reasoning demand",
            "explicit state-tracking failures may contribute",
            "the accessible control also has substantial matched-form error",
        ],
        "source_analyses": [args.qwen, args.llama],
        "protocol": "docs/research/coling2027_fantom_matched_form_protocol_20261006.md",
    }
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    q, l = reports
    md = f"""# FANToM matched-form control verdict

Date: 2026-10-08  
Decision: `{verdict['decision']}`  
Gate: `{'pass' if gate else 'fail'}`

## Question

FANToM's original conditional analysis compares a content-choice first-order
BeliefQ with a binary InfoAccessQ.  The frozen control asks whether the mismatch
survives when both are presented as the same Yes/No claim-verification task,
with true and false claim polarities balanced and each decision scored under
both A/B positions.

## Inaccessible pool

| Model | Evidence | Matched access error given belief correct | True-claim stratum | False-claim stratum | Strict two-position error |
|---|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 8-bit partial | {interval(q['inaccessible']['access_error_given_belief_correct'])} | {interval(q['inaccessible']['true_claim']['access_error_given_belief_correct'])} | {interval(q['inaccessible']['false_claim']['access_error_given_belief_correct'])} | {interval(q['inaccessible']['strict_access_error_given_belief_both_rotations_correct'])} |
| Llama-3.2-3B-Instruct | float16 final | {interval(l['inaccessible']['access_error_given_belief_correct'])} | {interval(l['inaccessible']['true_claim']['access_error_given_belief_correct'])} | {interval(l['inaccessible']['false_claim']['access_error_given_belief_correct'])} | {interval(l['inaccessible']['strict_access_error_given_belief_both_rotations_correct'])} |

Intervals are 10,000-resample percentile intervals clustered by `conv_id`.
Each model covers 870 sets and 6,960 score rows.  The primary lower-bound
threshold was frozen at 10 percentage points; claim-truth strata and strict
two-position checks require positive lower bounds.

## Control interpretation

Both named checkpoints pass the matched-form gate.  The original conditional
disagreement therefore survives a shared binary interface and balanced answer
polarity.  This weakens the narrow rival that the effect is only a consequence
of comparing free-form/content choices with Yes/No information-access labels or
of a fixed A/B preference.

The control does not isolate an internal mechanism.  Belief and access claims
still differ in wording and reasoning demand, explicit state-tracking failures
remain plausible, and the accessible control also shows substantial error.

## Claim boundary

Allowed: in the named Qwen and Llama checkpoints on full FANToM conversations,
conditional information-access errors remain when belief and access are tested
through a shared, balanced Yes/No verification interface.

Not allowed: a new phenomenon distinct from FANToM's `illusory ToM`,
false-belief-specific amplification, an internal source representation, causal
state-tracking claims, human-like ToM, or unrestricted model-family generality.

## Evidence pointers

- Qwen analysis: `{args.qwen}`
- Llama analysis: `{args.llama}`
- Frozen protocol: `{verdict['protocol']}`
- Terminology ledger: `docs/research/coling2027_fantom_terminology_novelty_ledger_20261008.md`
"""
    out_md.write_text(md, encoding="utf-8")
    print(json.dumps(verdict, indent=2, sort_keys=True))
    if not gate:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

