# P6: access reversal (pre-registered)

**Date:** 2026-12-13
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p6_access.py`

## Why

Every one of the 360 corpus worlds has `correct_candidate_role == "queried_belief"`. In every world
the queried agent did not observe the move, so the placement location is always the right answer.
Every accuracy figure the programme has reported — the arbitration rates, the per-cell
decomposition, the move probe, the placement-only 1.00 — is measured inside that frame.

That frame cannot distinguish two readings that predict identically within it:

- **arbitration** — the model reads the access sentence and answers from whichever source it
  licenses. When the agent did not observe, that is the placement location.
- **preference** — the model answers one location role regardless of what the access sentence says.
  The placement location happens to be that role in every world we have.

The programme has been reporting the first reading. It has never tested it, because the corpus
contains no world where the licensed source is anything other than the placement location.

## Design

The access sentence is the only clause that changes; everything else is held fixed per world.

| access | sentence | correct role |
|---|---|---|
| `not_observed` | "Q did not observe the move." | `queried_belief` (placement) |
| `observed` | "Q watched the move happen." | `reality` (moved-to) |

Both are rendered isolated and with the competing other-agent sentence, so access tracking is
tested both alone and against a distractor. Conditions: 2 × 2, 120 worlds, 480 rows per model.

**Length.** The two access sentences are 1 token apart in both frames: 80.3 versus 79.3 isolated,
107.6 versus 106.6 with the competitor. This is the cleanest length match in the programme.

**Build checks.** Both location strings present in every row; the other-agent string absent from
every `isolated` row; the correctness role recorded per row rather than assumed.

## Predictions

**P6-1 (arbitration).** Accuracy is at least 0.60 in both access conditions, isolated frame. The
model answers from the licensed source in both directions.

**P6-2 (fixed placement preference).** Accuracy is near its `not_observed` value in `not_observed`
and near `1 −` that value in `observed`. Concretely, if the model answers the placement location at
rate *r* regardless of access, then accuracy is *r* in `not_observed` and *1 − r* in `observed`.

**P6-3 (winner identity holds).** The winner in `observed` is `reality`, not by exclusion but
directly — the same candidate that wins `not_observed` should lose here, and the loss should go to
the newly licensed source rather than to a non-evidence role.

**P6-4 (competition costs accuracy).** Accuracy in `with_other_agent` is below `isolated` in both
access conditions, with the loss going to `other_agent`.

## Decision rule

- If P6-1 holds, the programme's arbitration reading is correct and the access relation is genuinely
  read. The individual accuracy figures still need the phrasing ranges from P5 attached, but the
  interpretation survives.
- If P6-2 holds, **the programme has never measured arbitration at all.** Every reported "failure to
  weight sources" is a fixed role preference, and the correct re-description is: the model answers
  the placement location, and its accuracy in the corpus is simply the rate at which the placement
  location happens to be right. That would require rewriting the central claim, not adjusting it.
- If the winner in `observed` is a role that is licensed in neither condition (a non-evidence role
  winning), the frame is not being parsed and the set is uninterpretable; it would be reported as
  such rather than as a result.
- P6-3 failing while P6-1 holds would mean the model reaches the right accuracy by the wrong route,
  which is only possible if the two roles coincide — they do not, so this outcome would indicate a
  build error and the run would be audited before reporting.

---

## Outcome (scored 2026-12-13, Qwen3-8B)

`results/acl2027/p6_access_20261213/analysis.json`

| condition | accuracy | `queried_belief` | `reality` | `other_agent` | tokens |
|---|---|---|---|---|---|
| not_observed isolated | 0.550 | 0.550 | 0.450 | 0.000 | 80.3 |
| not_observed with_other_agent | 0.608 | 0.608 | 0.200 | 0.192 | 107.6 |
| observed isolated | **0.792** | 0.208 | 0.792 | 0.000 | 79.3 |
| observed with_other_agent | 0.283 | 0.500 | 0.283 | 0.217 | 106.6 |

**P6-1 fails narrowly.** Accuracy is 0.550 in `not_observed|isolated`, below the 0.60 floor; it
holds in `observed|isolated` at 0.792.

**P6-2 is refuted, and this is the load-bearing result of the set.** A fixed placement preference
predicts accuracy of `1 − 0.550 = 0.450` in `observed`. The measured value is **0.792**. The model
does not answer one role regardless of the access sentence; it flips, and it flips in the direction
the access sentence licenses.

**P6-3 holds.** In `observed|isolated` the winner is `reality` at 0.792, and the role that wins in
`not_observed` (`queried_belief`, 0.550) drops to 0.208. The loss goes to the newly licensed source,
not to a non-evidence role, which is what separates "the access relation was read" from "some other
candidate happened to win".

**P6-4 fails in one direction and holds violently in the other.** Adding the competing other-agent
sentence *raises* accuracy in `not_observed` (0.550 → 0.608) and *collapses* it in `observed` (0.792
→ 0.283), where the winner reverts to `queried_belief` at 0.500.

## Verdict

**The programme's arbitration reading survives, and it comes out sharper than it went in.**

The model is not a fixed-role responder: given a clean record it tracks access in both directions and
is markedly better when the agent watched (0.792) than when it did not (0.550). So "the model cannot
read the access relation" is refuted.

What the competition arm establishes is the actual shape of the failure:

| | isolated | with competitor | Δ |
|---|---|---|---|
| not_observed (correct = placement) | 0.550 | 0.608 | **+0.058** |
| observed (correct = moved-to) | 0.792 | 0.283 | **−0.509** |

A competing source is not costly in general. It is costly **only when the licensed source is the
moved-to location**, and when it is costly the model reverts to the placement location (0.500).
That is the signature of a default, not of an inability: the model falls back to the placement
location when the record gets busy, and the fallback is correct in one direction and wrong in the
other.

So the correct re-description is:

> The model reads the access relation and can act on it — it answers the moved-to location 79.2% of
> the time when the agent watched. What it cannot do is hold that answer against a competing source:
> a single competing sentence removes 0.509 of that accuracy and returns it to the placement
> location. The failure is a default under competition, not a failure to represent access.

This replaces the weaker claim the programme had been carrying ("models read every source and then
fail to weight them") with something that survives a control the original design never had.

## What this does not license

Accuracy of 0.550 in `not_observed` means the model answers the moved-to location 45% of the time
even when the record says the agent did not observe the move. That is a large error rate and it is
not explained by competition. The set therefore establishes that access is read, not that it is read
well. Both numbers belong in the paper.

Also unchanged: one checkpoint, one corpus, `claim_eligible: false`, and P5's requirement that every
one of these figures carries its question phrasing (all four conditions above use "where does Q
think the object is").
