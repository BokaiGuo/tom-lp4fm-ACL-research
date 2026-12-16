# P3: relational complexity (pre-registered)

**Date:** 2026-12-12
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p3_complexity.py`

## Why

B1 failed on all five checkpoints, but its design changed two things at once: the number of
sources and the number of relations that must be chained. Review 2's point is that relational
arity, not source count, is the variable that should predict failure. This set holds the
candidate set at four throughout and varies only chain depth and question order.

## Design

| Factor | Levels |
|---|---|
| depth | 1 / 2 / 3 unobserved moves chained through distinct locations |
| question | `belief` ("where does Q think it is") vs `nested` ("where does O think Q thinks it is") |

Both questions have the same correct answer — the placement location — so a difference between
them is computational, not a difference in which candidate is correct. 6 conditions × 120
worlds = 720 rows.

**Length is not matched and cannot be:** each additional move adds a sentence. Prompt tokens
run 82.3 (d1, belief) to 128.2 (d3, nested). Any depth effect is therefore reported alongside
token counts and cannot be attributed to depth alone; the question-order contrast at fixed
depth is the clean comparison (4.1 tokens apart).

## Predictions

**P3-1.** Accuracy declines with depth: `p(belief)` at d3 is at least 0.15 below d1 for
Qwen3-8B.

**P3-2.** Nested is harder than first-order at equal depth: `nested` is at least 0.10 below
`belief` at each depth.

**P3-3.** Phi and Mistral stay above 0.85 at d1 and d2; d3 is reported without prediction.

## Decision rule

- If P3-1 holds and P3-2 holds, complexity is a real axis and the paper's B1 failure should be
  re-described in terms of chain depth rather than source count.
- If only the length-correlated trend appears (d1 > d2 > d3 but nested ≈ belief), depth is not
  separable from prompt length in this design and P3 needs a length-matched construction before
  any claim.
- If neither holds, the B1 failure is not about relational complexity at all, and the next
  candidate is candidate-set composition, not chain depth.

---

## Outcome (scored 2026-12-12, Qwen3-8B)

`results/acl2027/p3_complexity_20261212/analysis.json`

| condition | p(belief) | p(current) | p(intermediate) | tokens |
|---|---|---|---|---|
| d1 belief | 0.692 | 0.308 | 0.000 | 82.3 |
| d1 nested | 0.658 | 0.342 | 0.000 | 86.4 |
| d2 belief | 0.567 | 0.350 | 0.083 | 103.1 |
| d2 nested | 0.483 | 0.325 | 0.192 | 107.3 |
| d3 belief | 0.492 | 0.342 | 0.167 | 124.0 |
| d3 nested | 0.392 | 0.358 | 0.250 | 128.2 |

`current` = the destination of the final move; `intermediate` = locations the object passed
through and left. Missing mass is always zero here — no row was won by an unused role.

**P3-1 holds.** d1 belief 0.692 to d3 belief 0.492, a drop of 0.200, above the 0.15 threshold.

**P3-2 does not hold.** The nested-minus-belief gap is 0.034 (d1), 0.084 (d2), 0.100 (d3). The
criterion asked for at least 0.10 at *each* depth; only d3 reaches it, and exactly at the
boundary. The pre-registered rule therefore does **not** license a claim about depth.

**The decomposition is more informative than the trend.** The "answer the current location"
policy runs at 0.338 pooled, and does not vary with depth (0.308-0.358 across all six
conditions). All of the belief decline is carried by *intermediate* locations entering the
candidate set: 0.000 at d1, 0.167 at d2, 0.250 at d3 for the nested question.

Two mechanisms are therefore separated:

1. a fixed-rate current-state policy, independent of chain length;
2. a mention-driven accumulation of superseded locations, linear in chain length.

**Why this is not yet a claim.** Depth is perfectly collinear with two other things by
construction: distinct locations named in the record (2 / 3 / 4) and prompt length
(82.3 / 103.1 / 124.0 tokens, +20.8 per added move sentence). Since the programme's established
result is that a location captures the answer only when it is named as a *move*, the confound
has a specific and testable resolution: hold the distinct-location count at four and the token
count fixed, replacing move sentences with non-move directory mentions. That is P3b.

## P3b (defined by this outcome): exposure-matched depth

Every condition names four distinct locations and runs at approximately 124 tokens:

| condition | record |
|---|---|
| d1 + 2 mentions | placement L0, move L0->L1, two directory mentions naming L2 and L3 |
| d2 + 1 mention | placement L0, move L0->L1, move L1->L2, one directory mention naming L3 |
| d3 | placement L0, three moves ending at L3 |

Token budget: 82.3 + 2 x 20.8 = 123.9 and 103.1 + 20.8 = 123.9 against d3's 124.0.

This separates three readings that P3 could not:

- if directory mentions capture as much as chained moves, depth is mere exposure and P3's trend
  is a mention effect;
- if they do not, depth is real and the current-state/intermediate split above is the finding;
- if they capture partially, the two contributions are additive and reportable as such.
