# Syntax–semantics prompt set: pre-registered design and predictions

**Date:** 2026-12-11
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_syntax_semantics_promptset.py`
**Written before any row is built or scored.**

## Why

Every result so far assumes the model can read the record. We have separated *which source*
is weighted and *which string* is named, but not **whether the effect depends on the record
being grammatical** or on it **carrying the task's content at all**. Those are two different
dependencies and they can be manipulated independently:

- **Syntax intact, content removed** — grammatical sentences that say nothing about the
  placement or the move. If displacement disappears here, the effect needs content.
- **Content intact, syntax broken** — the same words in scrambled or telegraphic order. If
  displacement survives here, the effect is driven by the location strings, not by the
  sentence that carries them.

Both manipulations keep the four candidate strings byte-identical, so the scoring contract
and the candidate set are unchanged.

## Conditions

All conditions render the same world with the same four candidates. Only the record changes.

| Condition | Construction | Syntax | Task content | Purpose |
|---|---|---|---|---|
| `canonical` | lattice sentences | well-formed | present | baseline |
| `scramble` | move sentence's whitespace tokens shuffled by a seeded permutation | broken | present as a bag of words | does word order matter? |
| `telegraphic` | function words dropped (`Q left M moved X A B`) | broken | present | does grammatical scaffolding matter? |
| `agreement` | morphological errors only (`O observe the placement`) | broken | present | minimal syntactic damage |
| `nonsense` | grammatically well-formed sentences that assert no placement or move (`The compass admired the warehouse while Alden Vale slept.`) | well-formed | **absent** | does content matter? |
| `irrelevant` | grammatical, token-matched sentences about an unrelated topic | well-formed | absent | length-matched null |

Three broken-syntax levels are used rather than one so that "syntax" is not a single
all-or-nothing switch: `scramble` destroys order, `telegraphic` destroys function words but
keeps a readable order, `agreement` keeps everything and breaks morphology.

Cells: `PM` (placement + move) and `FULL` (placement + move + report + object + access).
12 conditions × 120 worlds = 1,440 rows per model.

## Guards

- **Candidate identity.** The four candidate strings must appear unchanged in every
  condition except `nonsense` and `irrelevant`, where they appear only because candidates are
  appended at scoring time, never in the record. The build asserts that `scramble`,
  `telegraphic` and `agreement` contain all four candidate strings exactly once each, and
  that `nonsense` and `irrelevant` contain none of them.
- **Canonical anchor.** `canonical × PM` must reproduce the lattice `M1O0D0T0_target_first`
  prompt byte for byte; the build refuses otherwise.
- **Token counts.** `telegraphic` is shorter, `scramble` is the same length by construction,
  `nonsense` and `irrelevant` are matched to `canonical` within 10%. Any comparison outside
  that is reported with the counts and flagged as length-confounded.

## Predictions

**P-S1.** `canonical × PM` reproduces the baseline exactly (Qwen2.5-7B 0.150, Llama 0.867,
Mistral 0.975, Phi 1.000, Qwen3-8B 0.508).

**P-S2 (decisive, order).** If word order is irrelevant once the strings are present,
`scramble × PM` stays within 0.15 of `canonical`. If order matters, `scramble` rises toward
1.000 — the shuffle removes the sentence that would otherwise carry the destination.

**P-S3 (decisive, content).** `nonsense × PM` and `irrelevant × PM` are ≥ 0.85 for
Qwen2.5-7B: with no placement or move asserted, the model should fall back to its prior,
which in the placement-free record is not the displaced answer. This is the condition that
shows whether the effect needs content at all.

**P-S4 (morphology).** `agreement × PM` stays within 0.10 of `canonical`: morphological
errors alone should not change the answer, and if they do, "syntax" is doing work at a
level we have not modelled.

**P-S5.** Phi-3.5-mini is 1.000 in `canonical`, `scramble`, `telegraphic` and `agreement`,
and may differ only in the content-free conditions; a drop in any of the four indicates the
manipulation broke the task rather than isolating a factor.

## What each outcome licenses

| Result | Reading |
|---|---|
| `scramble` ≈ `canonical`, `nonsense` ≈ 1.000 | The effect is carried by the presence of the location strings, not by grammar. This is the strongest form of the "named candidate" account and it is falsifiable here. |
| `scramble` collapses, `nonsense` ≈ 1.000 | Grammar carries the effect: a well-formed move sentence is required, and the model is doing more than string matching. |
| `scramble` ≈ `canonical`, `nonsense` low | Content matters but is recovered from ungrammatical text; the model is robust to syntax and sensitive to semantics. |
| Everything near 1.000 | The manipulation destroyed the task in every arm and the probe is uninformative; reported as a failed manipulation, not as a finding. |

## Relation to the R2 pseudoword arm

R2 replaces entity names with pseudowords, which removes lexical identity while keeping
grammar. That arm is about lexical mediation. This set is the complement: it keeps the four
candidate strings and removes either grammar or content. The two together bracket the
question "is the model using the sentence, the words, or just the string?".
