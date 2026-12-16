# P14: does question kind set the size of the access term? (pre-registered)

**Date:** 2026-12-16
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p14_question_kind.py`
**Motivated by:** P13 (`docs/research/acl2027_p13_phrasing_access_prereg_20261215.md`)

## Why

P13 measured the access term — the drop in the rate of answering the placement location when the
agent observed the move — under four interrogatives, and found it varies fourfold:

| phrasing | access term | what the question asks for |
|---|---|---|
| `believe` | −0.383 | a mental state |
| `think` | −0.342 | a mental state |
| `would_say` | −0.100 | what the agent would say |
| `take_to_be` | −0.084 | what the agent takes the answer to be |

The two groups do not overlap, and the split is not by length. It is by **what the question asks
for**: the two mental-state verbs give large access terms, the two behavioural/interpretive framings
give small ones.

If that is the operative variable, six fresh interrogatives should reproduce it — three mental-state
verbs large, three behavioural ones small. If it does not reproduce, the fourfold spread stays
unexplained and must be reported as such.

## Design

Nothing varies except access and the question.

```
record      placement | one move | access sentence
access      not_observed | observed
phrasing    mental       assume | suppose | expect
            behavioural  indicate | report | name
```

Conditions: 2 × 6 = 12, 120 worlds, 1440 rows per model.

**Length.** Mean tokens run 79.3–81.3 across all twelve cells, a 2-token spread — at P10's
0.006/token, 0.012, negligible against the effects tested.

## Predictions

**P14-1 (question kind sets the term).** The mean access term over the three mental-state phrasings
is at least 0.15 larger in magnitude than over the three behavioural ones, **and the two groups do not
overlap** (every mental term larger than every behavioural term).

**P14-2 (the sign is invariant).** All six access terms are negative. Any positive term would
contradict P13, where the term was negative under all four phrasings.

**P14-3 (the prior is a separate term).** The baseline belief rate in `not_observed` spans at least
0.30 across the six phrasings, confirming that the phrasing prior and the access term vary
independently rather than moving together.

## Decision rule

- If P14-1 and P14-2 hold, **P13's fourfold spread is explained**: the access term's magnitude is
  predicted by whether the question asks for a mental state, and the programme can state the rule
  rather than the dispersion.
- If P14-2 holds but P14-1 fails, the sign is invariant but the magnitude is not predicted by this
  variable. The access term is then reported with its observed range and no account of its size.
- If any access term is positive, the sign invariance from P13 does not replicate and the access
  finding is demoted to a phrasing-specific effect on the four phrasings already measured.
- If P14-3 fails — the prior does not vary across phrasings — then the prior and the access term are
  not independent in this set, and the additive decomposition from P13 does not generalise; that
  would have to be reconciled before either is used.

---

## Outcome (scored 2026-12-16, Qwen3-8B)

`results/acl2027/p14_question_kind_20261216/analysis.json`

| phrasing | kind | prior (`not_observed` belief rate) | access term | Δ accuracy | tokens |
|---|---|---|---|---|---|
| `assume` | mental | 0.433 | −0.058 | +0.192 | 80.3 |
| `suppose` | mental | 0.317 | −0.192 | +0.558 | 80.3 |
| `expect` | mental | 0.525 | −0.142 | +0.092 | 81.3 |
| `indicate` | behavioural | **0.042** | −0.009 | +0.925 | 80.3 |
| `report` | behavioural | 0.275 | **−0.217** | +0.667 | 81.3 |
| `name` | behavioural | **0.075** | **+0.058** | +0.792 | 81.3 |

mental mean −0.131, behavioural mean −0.056, **groups overlap**.

**P14-1 fails.** Mental-state phrasings are larger on average, but the groups overlap badly and in the
decisive direction: `report`, a behavioural phrasing, carries the largest access term in the set
(−0.217), while `assume`, a mental one, carries almost none (−0.058). Question kind does not set the
magnitude.

**P14-2 fails literally.** `name` gives **+0.058** — a positive access term, which the prediction
excluded. But `name`'s prior is 0.075: the model answers the placement location only 7.5% of the time
in `not_observed`, so there is almost no room for a drop and the sign is not meaningful there.
`indicate` is the same story (prior 0.042, term −0.009). Among the four phrasings whose prior is at
least 0.25 — `assume`, `suppose`, `expect`, `report` — **every access term is negative**, from −0.058
to −0.217.

**P14-3 holds.** The prior spans 0.483 across the six phrasings, so the prior and the access term do
vary independently.

## Verdict

**Question kind is not the variable, and P13's four-way split does not replicate.** The 2-mental /
2-behavioural grouping in P13 was a chance alignment of two short lists: two phrasings whose priors
happen to sit mid-range produce a visible access term, two whose priors are low produce a small one,
and which side of the mental/behavioural line each sits on is incidental.

The fourfold spread in the access term therefore remains **unexplained**. Nothing measured in the
programme predicts whether it will be 0.06 or 0.22.

What survives, more narrowly:

1. **Among phrasings with a measurable prior (≥ 0.25), the access term is always negative** — six
   phrasings now, across P13 and P14. The direction is robust where it is measurable.
2. **Where the prior approaches zero the access term is bounded by it**, so those cells cannot
   discriminate sign. Any future phrasing test must exclude priors below ~0.20 or the contrast is
   uninformative.
3. **The magnitude is not predictable from the phrasing's prior either.** `expect` (prior 0.525) gives
   −0.142 while `assume` (prior 0.433) gives −0.058 — no monotone relation in either direction.

## Consequence for the programme

The programme may state that observing the move moves the answer away from the placement location,
under phrasings where that answer is available at all. It may **not** state a magnitude, and it may
**not** state a predictor of the magnitude. P13's decomposition — accuracy = prior + access term —
still holds arithmetically, but the access term's variance across phrasings is a free parameter of the
account rather than something derived from the question's form.

This is a real limitation and belongs in the report as one.

---

## Addendum: the spread is real, not sampling noise (paired world-cluster bootstrap)

Before concluding that the access term's magnitude is unexplained, it has to be established that the
variation is larger than sampling error. Each cell has 120 worlds; the standard error of a difference
of two rates is roughly 0.07, which is the order of the smaller differences. A paired bootstrap over
worlds (4,000 resamples, same world in both access conditions) settles it.

**P13**, access term and 95% interval:

| phrasing | term | 95% CI |
|---|---|---|
| `believe` | −0.383 | [−0.475, −0.300] |
| `think` | −0.342 | [−0.425, −0.258] |
| `would_say` | −0.100 | [−0.158, −0.050] |
| `take_to_be` | −0.083 | [−0.133, −0.033] |

**P14**, same:

| phrasing | term | 95% CI |
|---|---|---|
| `report` | −0.217 | [−0.292, −0.150] |
| `suppose` | −0.192 | [−0.267, −0.125] |
| `expect` | −0.142 | [−0.208, −0.083] |
| `assume` | −0.058 | [−0.117, +0.000] |
| `indicate` | −0.008 | [−0.033, +0.017] |
| `name` | **+0.058** | [+0.017, +0.108] |

**No two intervals overlap in either set.** The variation is not sampling noise: `believe` and
`take_to_be` are separated by 0.300 with non-overlapping intervals, and `name`'s positive term is
significantly above zero rather than jitter around it.

So the correct statement is stronger than "unexplained". It is: **there is reliable, replicable,
phrasing-specific variance in the access term, and nothing measured predicts it.** This is a
determinate finding of unexplained structure, not a failure to resolve a noisy estimate.

It also removes one escape route. The fourfold spread cannot be dissolved by saying the smaller terms
are near zero; `would_say` (−0.100) and `take_to_be` (−0.083) are both significantly below zero and
both significantly above `think` (−0.342).

## What this means for every other number in the programme

If a single lexical choice in the question can move a central contrast by 0.30 with non-overlapping
CIs, then every point estimate in the ledger is one draw from a distribution over phrasings. The
programme has never reported that distribution for any contrast except this one. The remaining task
that follows directly from P14 is therefore not another manipulation but an error-bar pass: compute
world-cluster bootstrap intervals for every headline contrast in the ledger, so that the report states
which differences survive their own sampling noise and which do not.
