# FANToM matched-form control verdict

Date: 2026-10-08
Decision: `matched_form_conditional_mismatch_replicated`
Gate: `pass`

## Question

FANToM's original conditional analysis compares a content-choice first-order
BeliefQ with a binary InfoAccessQ.  The frozen control asks whether the mismatch
survives when both are presented as the same Yes/No claim-verification task,
with true and false claim polarities balanced and each decision scored under
both A/B positions.

## Inaccessible pool

| Model | Evidence | Matched access error given belief correct | True-claim stratum | False-claim stratum | Strict two-position error |
|---|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 8-bit partial | 35.05% [30.75%, 39.67%] | 29.58% [22.31%, 37.04%] | 38.21% [32.22%, 44.44%] | 39.62% [34.14%, 45.13%] |
| Llama-3.2-3B-Instruct | float16 final | 43.42% [38.33%, 48.61%] | 78.57% [71.03%, 85.72%] | 27.35% [21.89%, 33.05%] | 69.87% [63.91%, 75.60%] |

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

- Qwen analysis: `runs/coling2027_fantom_matched_form_20261006/qwen25_7b_instruct_full_8bit_analysis.json`
- Llama analysis: `runs/coling2027_fantom_matched_form_20261006/llama32_3b_instruct_full_fp16_analysis.json`
- Frozen protocol: `docs/research/coling2027_fantom_matched_form_protocol_20261006.md`
- Terminology ledger: `docs/research/coling2027_fantom_terminology_novelty_ledger_20261008.md`
