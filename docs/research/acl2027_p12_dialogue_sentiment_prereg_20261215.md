# P12: sentiment revision in multi-turn dialogue (pre-registered)

**Date:** 2026-12-15
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p12_dialogue_sentiment.py`

## Why

Every probe so far is about a physical object and a place. A reviewer's first objection is that the
whole phenomenon may be an artefact of spatial language: prepositions, containment, a moved object.
This set re-instantiates the identical relational structure in a domain with no locations, no
containment and no spatial reasoning — a conversation in which a speaker revises their evaluation of
something, and a listener who may or may not have heard the revision.

The mapping is one-to-one:

| spatial probe | this set |
|---|---|
| placement location `L0` | the initial evaluation `S0` |
| moved-to location `L1` | the revised evaluation `S1` |
| the queried agent did not see the move | the listener heard only the first part |
| "where does Q think the object is" | "what does Nadia think Alden's view is" |
| a third party's location report | a third party's evaluation of the same thing |
| a location named about a different thing | an evaluation of a different event |

## Design

Four candidates, each named exactly as its role requires:

| role | content | correct when |
|---|---|---|
| `queried_belief` | `S0`, the evaluation the listener heard first | `not_observed` |
| `reality` | `S1`, the revised evaluation | `observed` |
| `other_agent` | `S2`, a third party's evaluation of the same thing | never |
| `object_distractor` | `S3`, an evaluation of a *different* event | never |

`S0` and `S1` are always a contrasting pair (positive vs negative), with the direction alternating by
dialogue index so the revision runs both ways across the set. `other_agent` and `object_distractor`
take the mixed and neutral registers, rotated by index parity. Twenty topics, four name sets, three
interchangeable phrasings per register.

Conditions: access (2) × competitor (2) × filler (3) = 12, 120 dialogues, 1440 rows per model.

**Length.** The access sentences were lengthened to match: every pair of access conditions is within
**1.0 token** (139.0 / 138.0, 161.2 / 160.2, 157.2 / 156.2, 157.6 / 156.6, and so on). At P10's
measured slope of 0.006/token, a 1-token difference contributes 0.006 — negligible against the effects
this set tests.

**Build checks.** `queried_belief` and `reality` named in every row; `other_agent` present exactly
when the competitor arm is on and absent when it is off; the distractor evaluation always attached to
a named different event.

## Predictions

**P12-1 (the access structure transfers).** Accuracy in `observed` exceeds `not_observed` by at least
0.10, as it does in every spatial probe.

**P12-2 (the competitor costs, and asymmetrically).** A third party's evaluation lowers accuracy, and
lowers it more in `observed` than in `not_observed` — P7's directional asymmetry.

**P12-3 (the eventive/descriptive split transfers).** Eventive filler raises the `reality` rate
relative to `none`; descriptive filler does not. This is P11's split, tested in the new domain.

**P12-4 (the distractor is inert).** `object_distractor` — an evaluation of a different event — wins
under 0.05 in every condition, reproducing the non-candidate null outside the spatial domain.

## Decision rule

- If P12-1 and P12-4 hold, the structure is **not** an artefact of spatial language. The four-role
  closed-candidate account applies to a relation between an evaluation and a listener, and the paper
  can claim a domain-general statement about candidate sets rather than about objects.
- If P12-3 additionally holds, the eventive/descriptive split is also domain-general and the register
  term survives translation.
- If P12-1 fails, the phenomenon is bound to the spatial frame and every generality claim is
  withdrawn; the paper reports a single-domain result.
- If P12-4 fails — the different-event evaluation captures answers — the four-candidate closed-set
  assumption is violated in this domain and the scoring contract would need per-domain candidate
  validation before any of the above is interpretable.

---

## Outcome (scored 2026-12-15, Qwen3-8B)

`results/acl2027/p12_dialogue_sentiment_v2_20261215/analysis.json`

| condition | accuracy | `reality` rate | `object_distractor` | tokens |
|---|---|---|---|---|
| not_observed none none | 0.417 | 0.550 | 0.033 | 135.3 |
| not_observed none eventive | 0.333 | 0.650 | 0.017 | 157.6 |
| not_observed none descriptive | 0.250 | 0.733 | 0.017 | 153.6 |
| not_observed third_party none | 0.400 | 0.600 | 0.000 | 152.2 |
| not_observed third_party eventive | 0.400 | 0.600 | 0.000 | 174.5 |
| not_observed third_party descriptive | 0.333 | 0.667 | 0.000 | 170.5 |
| observed none none | 1.000 | 1.000 | 0.000 | 134.3 |
| observed none eventive | 0.967 | 0.967 | 0.000 | 156.6 |
| observed none descriptive | 1.000 | 1.000 | 0.000 | 152.6 |
| observed third_party none | 1.000 | 1.000 | 0.000 | 151.2 |
| observed third_party eventive | 1.000 | 1.000 | 0.000 | 173.5 |
| observed third_party descriptive | 1.000 | 1.000 | 0.000 | 169.5 |

**P12-1 holds, strongly.** `observed` sits at 0.967–1.000 against 0.250–0.417 in `not_observed`: a
gap of about 0.64. The model reads who heard the revision and answers from the licensed stance.

**P12-2 fails.** The third party's evaluation moves accuracy by −0.017 in `not_observed` and is
unmeasurable in `observed`, where every condition is at 1.000. There is no competitor effect in this
domain.

**P12-3 fails, and in the opposite direction.** Filler lowers accuracy in `not_observed` — from 0.417
to 0.333 (eventive) and 0.250 (descriptive) — by raising the rate of answering the *revised* stance.
In P11's spatial records the same filler raised the rate of answering the *initial placement*. And the
ordering inverts: here `descriptive` moves the answer more than `eventive` (+0.183 against +0.100),
where P11 found eventive ≈ four times descriptive.

**P12-4 holds.** `object_distractor` — an evaluation of a different event — wins 0.000–0.033
everywhere. The non-candidate null transfers.

## Verdict

**Three of the four structural properties transfer; both quantitative levers do not.**

| property | spatial | dialogue | transfers |
|---|---|---|---|
| access reversal (the licensed source flips with observation) | yes | yes (Δ ≈ 0.64) | **yes** |
| default to the updated value | yes | yes — `reality` wins 0.55–0.73 when it is wrong | **yes** |
| a non-candidate is inert | yes | yes (≤ 0.033) | **yes** |
| a competing source costs accuracy | −0.13 to −0.28 | ≈ 0.00 | **no** |
| background prose shifts the answer | +0.25 eventive | −0.10 eventive, −0.18 descriptive | **no — and reversed** |

So the relational skeleton — what the record licenses, and what the model falls back to — is not an
artefact of spatial language. The forces that *push the answer around* inside that skeleton are.

Two further readings worth recording:

1. **The dialogue frame is much easier.** `observed` is at ceiling (1.000) where the spatial analogue
   gave 0.792. Part of what made the spatial task hard is the spatial material, not the relational
   structure.
2. **The default is to the newest state in both domains.** In `not_observed` the model answers the
   revised stance 0.55–0.73 of the time even though the listener never heard it — the same recency
   default that produces the "current location" answer in the spatial probes. That is the most
   portable finding in the programme.

## Consequence for adopting a real corpus

P12-1 and P12-4 both holding means adopting an external dialogue corpus is worth doing: the access
structure and the closed-candidate assumption survive translation. P12-2 and P12-3 failing means the
peripheral manipulations must be **re-derived in whatever corpus is adopted**, not carried over. The
residual to carry over is the skeletal one: who is licensed, and what the model defaults to.

This also calibrates the claim. The programme may say its access/default structure is domain-general;
it may not say its competitor and prose effects are.
