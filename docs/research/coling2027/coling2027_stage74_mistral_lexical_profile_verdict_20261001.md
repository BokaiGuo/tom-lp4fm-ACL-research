# Mistral second-profile lexical-interface verdict

Date: 2026-10-01

## Decision

The frozen second lexical-profile replication passed. In
Mistral-7B-Instruct-v0.3, binary belief-versus-reality accuracy again concealed
typed wrong-source winners under complete equal-length two-token scoring.

This strengthens vocabulary robustness within the named checkpoint while also
showing that the effect magnitude and linguistic topology are vocabulary
sensitive.

## Structural completion

- 720/720 manifest rows and 720/720 score rows were present with identical
  unique stimulus IDs.
- All 20 independent worlds and 120 parent groups were present.
- All prompt hashes, 1,024/2,048-token lengths, candidate distinctness,
  two-token candidate checks, score types, and model identities passed.
- The two frozen vocabularies contain eight phrases each and have no wordpiece
  overlap; all 720 prompts change while their experimental identity fields stay
  aligned.
- The audit and paired comparison were rerun and reproduced byte-identically.

## Primary result

| Metric | First profile | Second profile |
|---|---:|---:|
| Binary accuracy | 88.19% | 89.31% |
| Typed accuracy | 85.42% | 78.75% |
| Hidden wrong-source rate | 2.78% [0.83%, 5.42%] | 10.56% [5.00%, 17.22%] |

The second-profile 95% world-bootstrap lower bound is above zero, so the frozen
primary replication gate passes.

The paired second-minus-first hidden-rate difference is +7.78 percentage
points [2.22, 14.58]. This descriptive interval excludes zero: the measurement
gap survives both profiles, but its magnitude is not vocabulary invariant.

## Topology diagnostics

| Linguistic axis | Gamma | 95% world-bootstrap interval | Interpretation |
|---|---:|---:|---|
| Description order | +0.898 | [0.294, 1.498] | positive in profile B; unresolved in profile A |
| Reference form | -0.231 | [-1.286, 0.782] | unresolved in both profiles |
| Negation / evidence | -1.232 | [-2.248, -0.086] | negative in both profiles |

The description-order change across profiles further blocks any
vocabulary-invariant topology claim. The stable negative negation/evidence
direction remains descriptive because topology was not the confirmatory gate.

## Execution boundary

One initial model-load attempt under the restricted sandbox could not access
CUDA and stopped before writing any score. The same frozen manifest was then
run in the approved GPU environment and completed all 720 rows without OOM.
This environment failure is not a partial scientific run.

## Allowed claim

In this named Mistral checkpoint, typed wrong-source capture remains positive
under two frozen, mutually wordpiece-disjoint, equal-length two-token candidate
vocabularies. Effect magnitude and description-order topology are
vocabulary-sensitive.

## Forbidden claim

Do not claim arbitrary-vocabulary invariance, vocabulary equivalence,
population-level model-family generality, natural-language prevalence, or an
internal causal source-selection mechanism.

This is a research-only verdict. No manuscript or submission package was
created, inspected, compiled, or modified.
