# FANToM matched-form research update

## Current research status

- Research mode: measurement / evaluation discovery, not a controller study.
- Readiness: `argument_shaped`; not `oral_shaped` or `oral_ready`.
- Manuscript and submission package: untouched.
- Source benchmark: official FANToM v1, 870 sets, 253 conversations; the two
  source annotation anomalies remain visible in the manifest and are not
  silently corrected.

## Scientific update

FANToM already names the broad cross-question failure `illusory ToM`. The new
matched-form run does not claim to discover that phenomenon. It tests a narrower
alternative explanation for our conditional decomposition: perhaps the earlier
BeliefQ-versus-InfoAccessQ mismatch was caused only by content-choice versus
Yes/No interfaces or by fixed answer-position preference.

The control uses the same full conversation, the same joining character, the
same claim-verification question, balanced true/false claim polarities, and both
A/B answer rotations for belief and information-access claims.

## Frozen result

| Model | Evidence | Sets | Rows | Inaccessible access error given belief correct | Strict two-position error |
|---|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 8-bit partial | 870 | 6,960 | 35.05% [30.75%, 39.67%] | 39.62% [34.14%, 45.13%] |
| Llama-3.2-3B-Instruct | float16 final | 870 | 6,960 | 43.42% [38.33%, 48.61%] | 69.87% [63.91%, 75.60%] |

Intervals are 10,000-resample percentile intervals clustered by `conv_id`.
Both models also pass the true-claim and false-claim positive-lower-bound
checks. The primary lower-bound threshold was fixed before scoring at 10
percentage points.

## What this establishes

The conditional access error persists under a shared binary verification
interface in both named checkpoints. This weakens the specific rival that the
earlier result is merely an artifact of multiple-choice/content-answer format,
fixed A/B position, or an unbalanced claim polarity.

## What it does not establish

- It is not a new phenomenon separate from FANToM's established `illusory ToM`.
- It is not evidence for a false-belief-specific amplification law: the
  accessible control also has substantial error, and inaccessible-minus-
  accessible contrasts are not a universal positive effect.
- It does not identify an internal source representation or causal state-
  tracking mechanism.
- It does not establish human-like ToM or unrestricted model-family generality.

## Next high-information discriminator

The strongest remaining rival is semantic demand rather than answer interface:
belief claims and access claims are still different propositions. The next
promotion gate, if pursued, should therefore compare the matched access claim
against a same-template, same-character answerability claim and a fact-claim
control, with the estimand and claim polarity frozen before scoring. If the
conditional error is shared by all proposition families, the correct result is
a general cross-question verification boundary. If it is selective to
information-access claims, the paper may support a narrower access-versus-belief
diagnostic. Either outcome is scientifically useful; adding more checkpoints
without this semantic control is not.

## Evidence pointers

- Cross-model verdict: `runs/coling2027_fantom_matched_form_20261006/cross_model_verdict.json`
- Reader-facing verdict: `docs/research/coling2027_fantom_matched_form_verdict_20261008.md`
- Frozen protocol: `docs/research/coling2027_fantom_matched_form_protocol_20261006.md`
- Novelty ledger: `docs/research/coling2027_fantom_terminology_novelty_ledger_20261008.md`
- Qwen scores: `runs/coling2027_fantom_matched_form_20261006/qwen25_7b_instruct_full_8bit_scores.csv`
- Llama scores: `runs/coling2027_fantom_matched_form_20261006/llama32_3b_instruct_full_fp16_scores.csv`

