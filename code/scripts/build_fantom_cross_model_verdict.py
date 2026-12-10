#!/usr/bin/env python3
"""Build a compact, source-linked FANToM cross-model research verdict."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def interval(metric: dict[str, Any]) -> str:
    return f"{pct(metric['estimate'])} [{pct(metric['ci_low'])}, {pct(metric['ci_high'])}]"


def model_summary(name: str, report: dict[str, Any]) -> dict[str, Any]:
    primary = report["pools"]["inaccessible"]
    control = report["pools"]["accessible"]
    contrasts = report["inaccessible_minus_accessible_contrasts"]
    return {
        "model": name,
        "evidence_tier": report["evidence_tier"],
        "n_sets": report["n_sets"],
        "n_score_rows": report["n_score_rows"],
        "rotation_disagreement_rate": report["rotation_disagreement_rate"],
        "inaccessible": {
            "n_sets": primary["n_sets"],
            "n_belief_correct": primary["n_belief_correct_sets"],
            "belief_accuracy": primary["belief_accuracy"],
            "n_belief_correct_graph_error": primary[
                "n_belief_correct_graph_error_sets"
            ],
            "conditional_graph_error": primary[
                "conditional_graph_error_given_belief_correct"
            ],
            "high_margin_graph_error": primary[
                "conditional_graph_error_given_1p5_odds_belief_margin"
            ],
            "n_belief_correct_target_error": primary[
                "n_belief_correct_target_character_error_sets"
            ],
            "target_error": primary["target_character_error_given_belief_correct"],
            "high_margin_target_error": primary[
                "target_character_error_given_1p5_odds_belief_margin"
            ],
            "strict_target_error": primary[
                "strict_target_character_error_given_belief_both_rotations_correct"
            ],
            "error_decomposition": primary[
                "belief_correct_subset_error_decomposition"
            ],
        },
        "accessible_control": {
            "n_sets": control["n_sets"],
            "n_belief_correct": control["n_belief_correct_sets"],
            "conditional_graph_error": control[
                "conditional_graph_error_given_belief_correct"
            ],
            "target_error": control["target_character_error_given_belief_correct"],
        },
        "inaccessible_minus_accessible": {
            "conditional_graph_error": contrasts[
                "conditional_graph_error_given_belief_correct"
            ],
            "target_error": contrasts["target_character_error_given_belief_correct"],
            "strict_target_error": contrasts[
                "strict_target_character_error_given_belief_both_rotations_correct"
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--llama", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    qwen_path = Path(args.qwen)
    llama_path = Path(args.llama)
    qwen = json.loads(qwen_path.read_text(encoding="utf-8"))
    llama = json.loads(llama_path.read_text(encoding="utf-8"))
    models = [
        model_summary("Qwen2.5-7B-Instruct (8-bit pilot)", qwen),
        model_summary("Llama-3.2-3B-Instruct (float16)", llama),
    ]

    same_character_pass = all(
        model["inaccessible"]["target_error"]["ci_low"] > 0
        and model["inaccessible"]["high_margin_target_error"]["ci_low"] > 0
        and model["inaccessible"]["strict_target_error"]["ci_low"] > 0
        for model in models
    )
    false_belief_amplification_pass = all(
        model["inaccessible_minus_accessible"]["target_error"]["ci_low"] > 0
        and model["inaccessible_minus_accessible"]["strict_target_error"]["ci_low"] > 0
        for model in models
    )
    complete = all(model["n_sets"] == 870 and model["n_score_rows"] == 8882 for model in models)
    verdict = {
        "decision": (
            "fantom_same_character_answer_inconsistency_replicated"
            if complete and same_character_pass
            else "fantom_same_character_answer_inconsistency_not_replicated"
        ),
        "complete": complete,
        "readiness": "argument_shaped",
        "same_character_one_to_one_gate": same_character_pass,
        "false_belief_specific_amplification_gate": false_belief_amplification_pass,
        "independent_sampling_unit": "conv_id",
        "bootstrap_resamples": 10000,
        "models": models,
        "allowed_claim": (
            "In the named Qwen and Llama checkpoints on FANToM full conversations, "
            "a correct first-order BeliefQ answer often coexists with an incorrect "
            "information-accessibility answer for that same target character."
        ),
        "forbidden_claims": [
            "The inconsistency is uniquely or universally amplified by false belief.",
            "The behavior identifies an internal causal source representation.",
            "The result establishes human-like theory of mind or model-family generality.",
            "The Qwen 8-bit pilot is a full-precision final result.",
        ],
        "strongest_surviving_rival": (
            "BeliefQ and Info-AccessQ differ in wording and task demands; the current "
            "behavioral evidence does not identify why their answers diverge."
        ),
        "terminology_decision": (
            "Use FANToM's established BeliefQ and Info-AccessQ labels and describe "
            "the conditional disagreement plainly; do not introduce a coined effect name."
        ),
        "source_analyses": [str(qwen_path), str(llama_path)],
    }

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    q = models[0]
    l = models[1]
    md = f"""# FANToM cross-benchmark verdict

Date: 2026-10-06

Decision: `{verdict['decision']}`  
Research readiness: `argument_shaped`, not `oral_ready`.

## What changed

The strongest remaining synthetic-task alternative was that binary-correct but
source-inconsistent behavior existed only in the constructed four-candidate
interface. FANToM provides a different, human-validated multi-party dialogue
surface: an official first-order BeliefQ and official per-character
Info-AccessQ labels. We did not invent four typed FANToM answers.

Across full conversations, correct BeliefQ answers frequently coexist with an
incorrect Info-AccessQ answer for the *same joining character*. This one-to-one
comparison removes the objection that complete-graph failure is merely the
mathematical consequence of requiring 3--5 binary judgments to all be correct.

## Confirmatory inaccessible pool

| Model | Evidence | BeliefQ correct | Complete graph wrong given BeliefQ correct | Same-character Info-AccessQ wrong | High-margin same-character wrong | Strict two-position same-character wrong |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 8-bit partial | {q['inaccessible']['n_belief_correct']}/642 | {q['inaccessible']['n_belief_correct_graph_error']}/{q['inaccessible']['n_belief_correct']} = {interval(q['inaccessible']['conditional_graph_error'])} | {q['inaccessible']['n_belief_correct_target_error']}/{q['inaccessible']['n_belief_correct']} = {interval(q['inaccessible']['target_error'])} | {interval(q['inaccessible']['high_margin_target_error'])} | {interval(q['inaccessible']['strict_target_error'])} |
| Llama-3.2-3B-Instruct | float16 final | {l['inaccessible']['n_belief_correct']}/642 | {l['inaccessible']['n_belief_correct_graph_error']}/{l['inaccessible']['n_belief_correct']} = {interval(l['inaccessible']['conditional_graph_error'])} | {l['inaccessible']['n_belief_correct_target_error']}/{l['inaccessible']['n_belief_correct']} = {interval(l['inaccessible']['target_error'])} | {interval(l['inaccessible']['high_margin_target_error'])} | {interval(l['inaccessible']['strict_target_error'])} |

Intervals are 10,000-resample percentile intervals clustered by `conv_id`.
"Strict two-position" requires the BeliefQ to be correct with the correct answer
under both A and B, and treats target Info-AccessQ success analogously.

Among BeliefQ-correct inaccessible sets, Qwen makes
{q['inaccessible']['error_decomposition']['n_false_attribution_errors']} false
access attributions and {q['inaccessible']['error_decomposition']['n_missed_access_errors']}
missed-access errors across
{q['inaccessible']['error_decomposition']['n_accessibility_questions_scored']}
per-character judgments. Llama makes
{l['inaccessible']['error_decomposition']['n_false_attribution_errors']} and
{l['inaccessible']['error_decomposition']['n_missed_access_errors']}, respectively,
across {l['inaccessible']['error_decomposition']['n_accessibility_questions_scored']} judgments.

## Boundary exposed by the accessible control

The gap is not uniquely a false-belief effect. Same-character error conditional
on a correct BeliefQ is {interval(q['accessible_control']['target_error'])} for
Qwen and {interval(l['accessible_control']['target_error'])} for Llama in the
accessible control. The inaccessible-minus-accessible contrast is
{interval(q['inaccessible_minus_accessible']['target_error'])} for Qwen but
{interval(l['inaccessible_minus_accessible']['target_error'])} for Llama. The
strict-position contrast includes zero in both models. Therefore the supported
object is answer-level insufficiency for a same-character epistemic judgment,
not a universal false-belief-specific amplification law.

## Relation to the existing synthetic evidence

The same Llama checkpoint previously showed 44.71% typed wrong-source capture
conditional on binary correctness in the synthetic four-candidate task, plus
balanced-label and two-token replications. The FANToM result does not reuse that
estimand or pool effect sizes. It supplies an external behavioral analogue on
naturalistic multi-party conversations: binary BeliefQ correctness does not
guarantee a consistent answer to the same character's information-accessibility
question.

## Claim boundary

Allowed: {verdict['allowed_claim']}

Not allowed:

- false-belief-specific amplification across model families;
- an internal causal source-selection mechanism;
- human-like theory of mind or unrestricted natural-language prevalence;
- treating the Qwen 8-bit pilot as full-precision final evidence.

The strongest surviving rival is task-form difference: BeliefQ and Info-AccessQ
use different wording and require different decisions. The next promotion gate
is literature-grounded differentiation from FANToM's existing `All*` and
character-consistency analyses, followed by a matched task-form control if the
nearest-work audit shows that conditioning on same-character BeliefQ correctness
is not already standard.

## Terminology ledger

| Candidate phrase | Operational meaning | Closest established vocabulary | Relation | Decision |
|---|---|---|---|---|
| same-character answer inconsistency | BeliefQ is correct while the joining character's Info-AccessQ is wrong | FANToM BeliefQ; Info-AccessQ; character answer consistency | neighboring | descriptive plain language |

No coined effect name is promoted. The filenames use `source_consistency` only
as an internal analysis handle.

## Evidence pointers

- Qwen analysis: `{qwen_path}`
- Llama analysis: `{llama_path}`
- Frozen protocol: `docs/research/coling2027_fantom_source_consistency_protocol_20261006.md`
- Manifest audit: `runs/coling2027_fantom_source_consistency_20261006/manifest_audit.json`
"""
    output_md.write_text(md, encoding="utf-8")
    print(json.dumps(verdict, indent=2, sort_keys=True))
    if not complete or not same_character_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
