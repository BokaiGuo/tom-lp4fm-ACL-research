# P11: is the register pull generic, or documentation semantics? (pre-registered)

**Date:** 2026-12-15
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p11_filler_domain.py`
**Motivated by:** P10 (`docs/research/acl2027_p10_length_slope_prereg_20261215.md`)

## Why

P10 found that 44 tokens of clerical filler raise the rate of answering the placement location by
+0.275 in `not_observed` and +0.284 in `observed` — the same amount in both directions, while
accuracy moves oppositely because the placement location is correct in only one of them.

There is an obvious rival explanation. The P10 trailers are about a shift report, a countersignature,
an office file and an archive. Every clause is about a **record**, which is the same conceptual domain
as a belief. The pull could therefore be semantic priming from documentation vocabulary, not an
effect of added prose as such. The two readings differ in what they license: a generic pull makes
context length a general confound in every ToM-style probe; documentation priming makes it a narrow,
nameable lexical effect.

## Design

Filler domain is varied at fixed length. Every filler is four clauses, names no location, and lands at
the same token count.

| filler | content | tokens (`not_observed` / `observed`) |
|---|---|---|
| `none` | — | 80.3 / 79.3 |
| `doc` | shift report, countersignature, office file, archive (P10's trailers) | 124.3 / 123.3 |
| `weather` | overcast afternoon, rain, clearing, the rest of the week | 123.3 / 122.3 |
| `object` | the physical condition of the object itself | 124.3 / 123.3 |
| `abstract` | unrelated notes of no bearing on the matter | 124.3 / 123.3 |

The four filled domains are within 1.0 token of each other in both access conditions.

Conditions: 5 filler × 2 access = 10, 120 worlds, 1200 rows per model.

**Build checks.** Both licensed locations present in every row; no filler imports `other_agent` or
`object_distractor`; `object` filler names the object but never a location.

## Predictions

**P11-1 (generic pull).** All four filled domains raise the belief rate by at least 0.15 over `none`,
and the four domains are within 0.10 of each other in both access conditions. The pull is a property
of added prose, not of what it says.

**P11-2 (documentation priming).** `doc` raises the belief rate by at least 0.15 while `weather` and
`object` stay below 0.10. The pull is lexical and record-specific.

**P11-3 (`object` filler separates salience from register).** The `object` domain names the queried
object but no location. If it behaves like `weather`, naming the object is irrelevant; if it behaves
like `doc`, the pull follows any content that refers back to the situation.

## Decision rule

- If P11-1 holds, the register pull is generic and **context length becomes a confound for every
  probe in the programme.** Every effect size measured under a fixed record length would then carry
  an unspecified length term, and the P4/P5 frame differences would need re-reading.
- If P11-2 holds, the pull is documentation priming. That is a narrower and more interesting claim —
  mention of records biases the model toward the belief register — and it does not contaminate the
  rest of the programme, because the standard record contains one such sentence at most.
- A mixed pattern (for example `doc` and `abstract` high, `weather` and `object` low) indicates
  priming from record-like language generally, and the effect is reported as a lexical class rather
  than as arithmetic length.
- If all four domains are near zero, P10's pull does not replicate and P10's result is withdrawn
  pending an audit of its build.

---

## Outcome (scored 2026-12-15, Qwen3-8B)

`results/acl2027/p11_filler_domain_20261215/analysis.json`

Belief-rate shift relative to `none`, at matched length (all four filled types 122.3–124.3 tokens):

| filler | `not_observed` | `observed` | content class |
|---|---|---|---|
| `doc` | **+0.275** | **+0.284** | eventive |
| `weather` | **+0.225** | **+0.250** | eventive |
| `object` | +0.033 | +0.092 | descriptive |
| `abstract` | +0.083 | +0.092 | descriptive |

**P11-1 fails.** Only two of four domains exceed the 0.15 threshold, and the four span 0.033 to 0.284 —
far more than the 0.10 band.

**P11-2 fails.** `weather` is nearly as strong as `doc` (+0.225 / +0.250 against +0.275 / +0.284), so
the pull is **not** documentation priming.

**P11-3 holds, in the negative direction.** `object` behaves like `abstract` (+0.033 / +0.092), not
like `doc`. Naming the queried object produces no pull. Object salience is not the driver.

## What the split is

The four domains divide cleanly by whether they narrate **events that happened in the world**:

| class | domains | mean shift, `not_observed` | mean shift, `observed` |
|---|---|---|---|
| eventive | `doc`, `weather` | **+0.250** | **+0.267** |
| descriptive | `object`, `abstract` | +0.058 | +0.092 |

A fourfold difference at identical length. `doc` and `weather` have nothing in common except that
each describes a sequence of things that occurred; `object` and `abstract` describe states and
explicitly disclaim relevance ("none of them concerned the same matter", "otherwise in reasonable
condition").

So the pull is neither generic to added prose nor specific to record vocabulary. It is specific to
**added world-events**.

## Consequences

**Good news for the rest of the programme.** P11-1's stated consequence — that context length becomes
a confound for every probe — does **not** fire. Added descriptive text does not move the answer
(+0.06 to +0.09). The standard records used throughout the programme are descriptive apart from the
event sentences that are the manipulation, so the other probes are not contaminated by a hidden
length term.

**What the register term becomes.** It is not a length term but an event term: background sentences
that describe events increase the probability of answering the placement location by ~0.25,
independently of access. That is consistent with the placement location being the earliest event in
the record and added events strengthening the record's event history.

**P8 is now explicable rather than merely contradictory.** P8's filler — "a routine maintenance check
was logged for the object … the check recorded no location at all" — is eventive, yet it *lowered*
accuracy in `not_observed` (0.617 → 0.408). The difference from P11's eventive fillers is that P8's
asserts the **absence of location evidence**. So the sign of the effect depends on whether added
events carry or deny location information; P11's carry none and pull toward the earliest location,
P8's deny location and push away from it.

## Open question this leaves

The eventive/descriptive split is confounded with a second variable that this design does not
separate: `doc` and `weather` are both **unrelated to the agents and the object**, while `object` and
`abstract` are **about the situation**. An eventive filler about the same agents — for example a
sentence describing the queried agent doing something else entirely — would decide whether the
driver is event structure or unrelatedness. That is the next set.
