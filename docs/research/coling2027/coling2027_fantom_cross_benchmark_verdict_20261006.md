# FANToM cross-benchmark verdict

Date: 2026-10-06

Decision: `fantom_same_character_answer_inconsistency_replicated`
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
| Qwen2.5-7B-Instruct | 8-bit partial | 107/642 | 84/107 = 78.50% [70.37%, 85.86%] | 41/107 = 38.32% [29.03%, 47.96%] | 40.40% [30.53%, 50.48%] | 44.78% [32.86%, 56.67%] |
| Llama-3.2-3B-Instruct | float16 final | 62/642 | 49/62 = 79.03% [67.95%, 89.23%] | 26/62 = 41.94% [28.81%, 54.69%] | 41.67% [27.27%, 56.86%] | 66.67% [48.00%, 85.71%] |

Intervals are 10,000-resample percentile intervals clustered by `conv_id`.
"Strict two-position" requires the BeliefQ to be correct with the correct answer
under both A and B, and treats target Info-AccessQ success analogously.

Among BeliefQ-correct inaccessible sets, Qwen makes
81 false
access attributions and 54
missed-access errors across
448
per-character judgments. Llama makes
34 and
50, respectively,
across 256 judgments.

## Boundary exposed by the accessible control

The gap is not uniquely a false-belief effect. Same-character error conditional
on a correct BeliefQ is 25.36% [18.91%, 32.09%] for
Qwen and 49.32% [42.03%, 56.76%] for Llama in the
accessible control. The inaccessible-minus-accessible contrast is
12.96% [0.99%, 24.71%] for Qwen but
-7.39% [-22.38%, 8.13%] for Llama. The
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

Allowed: In the named Qwen and Llama checkpoints on FANToM full conversations, a correct first-order BeliefQ answer often coexists with an incorrect information-accessibility answer for that same target character.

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

- Qwen analysis: `runs/coling2027_fantom_source_consistency_20261006/qwen25_7b_instruct_full_8bit_analysis.json`
- Llama analysis: `runs/coling2027_fantom_source_consistency_20261006/llama32_3b_instruct_full_fp16_analysis.json`
- Frozen protocol: `docs/research/coling2027_fantom_source_consistency_protocol_20261006.md`
- Manifest audit: `runs/coling2027_fantom_source_consistency_20261006/manifest_audit.json`
