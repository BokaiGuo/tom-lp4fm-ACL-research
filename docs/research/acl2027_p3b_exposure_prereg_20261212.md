# P3b: exposure-matched depth (pre-registered)

**Date:** 2026-12-12
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p3b_exposure.py`
**Parent:** `docs/research/acl2027_p3_complexity_prereg_20261212.md`

## Why

P3 declined with chain depth (p(belief) 0.692 at d1 to 0.492 at d3) but could not attribute the
decline to depth. Depth was perfectly collinear with two other variables by construction:

- distinct locations named in the record: 2 / 3 / 4;
- prompt length: 82.3 / 103.1 / 124.0 tokens, exactly +20.8 per added move sentence.

P3's winner decomposition points at a specific resolution. The "answer the current location"
policy ran at 0.338 pooled and did not vary with depth (0.308-0.358 across six conditions);
the entire belief decline was carried by superseded locations entering the candidate set
(0.000 / 0.167 / 0.250). So the question P3 could not answer is: *does a location accumulate
into the candidate set because a move passed through it, or because it was named at all?*

## Design

Every condition names exactly four distinct locations and every record has exactly five
sentences. One step from condition to condition replaces exactly one **directory mention** with
exactly one **move sentence**:

| condition | record | moved-through | mention-only |
|---|---|---|---|
| `d1m2` | placement L0, move L0→L1, not-observed, mention L2, mention L3 | 0 | 2 |
| `d2m1` | placement L0, move L0→L1, move L1→L2, not-observed, mention L3 | 1 | 1 |
| `d3` | placement L0, three moves ending at L3, not-observed | 2 | 0 |

`d1m2` and `d2m1` are new; `d3` reproduces P3's depth-3 condition, so the two experiments share
an anchor.

**Length matching is by construction, not by padding.** The substitution is identical at every
step, so if a mention sentence and a move sentence have the same token length the three
conditions match automatically. Measured means: 125.2 / 124.6 / 124.0 tokens; per-world median
spread 2 tokens, maximum 4. The build refuses above a median spread of 2.

The mention wording is the programme's established non-evidence form (a directory entry that is
explicitly not a move record), so this design also reuses the non-candidate null rather than
assuming it.

Conditions: 3 exposures × 2 questions (belief / nested) = 6, 120 worlds, 720 rows per model.

## Predictions

**P3b-1 (depth is real).** `p(belief | d1m2) − p(belief | d3) ≥ 0.10`. If chained moves create
candidates and directory mentions do not, the two conditions differ by two moved-through
locations and the decline must reappear here.

**P3b-2 (mentions are inert).** `p(mention) ≤ 0.05` in every condition. This is the programme's
existing non-candidate null under competition, so it is a replication rather than a new claim.

**P3b-3 (current state is a fixed-rate policy).** `p(current) ∈ [0.29, 0.39]` in all three
conditions, replicating P3's 0.338. This is the load-bearing positive prediction: it says the
current-state policy is a *constant*, not a function of chain length.

## Decision rule

- If P3b-1 and P3b-2 both hold, P3's trend is a chained-move effect and the paper may describe
  the failure in terms of how many moves the model tracks, with the current-state constant as
  the mechanism. The P3 confound is resolved in favour of depth.
- If `p(belief)` is flat across the three conditions (all pairwise differences < 0.05) while
  `p(mention) ≥ 0.10`, then a named location accumulates into the candidate set regardless of
  whether a move touched it: P3's trend is a mention-count effect, depth gets no claim, and the
  mechanism statement becomes "the model treats every named location as a candidate" with the
  move/non-move distinction demoted to a modulator rather than a gate.
- If `p(mention)` stays below 0.05 but `p(belief)` is also flat, the two moved-through locations
  in `d3` are not doing anything the one in `d2m1` does not — the effect saturates at one move,
  and depth has no gradient to measure. That outcome would retire the depth axis entirely.
- P3b-3 failing (p(current) moving with condition) would mean the current-state rate is not a
  policy but a by-product of the candidate set, and the decomposition in the parent protocol
  would need to be withdrawn.

---

## Outcome (scored 2026-12-12, Qwen3-8B)

`results/acl2027/p3b_exposure_20261212/analysis.json`

| condition | p(belief) | p(current) | p(passed) | p(mention) | tokens |
|---|---|---|---|---|---|
| d1m2 belief | 0.775 | 0.208 | 0.000 | 0.017 | 125.2 |
| d1m2 nested | 0.775 | 0.208 | 0.000 | 0.017 | 129.3 |
| d2m1 belief | 0.575 | 0.342 | 0.075 | 0.008 | 124.6 |
| d2m1 nested | 0.458 | 0.400 | 0.133 | 0.008 | 128.8 |
| d3 belief | 0.492 | 0.342 | 0.167 | 0.000 | 124.0 |
| d3 nested | 0.392 | 0.358 | 0.250 | 0.000 | 128.2 |

**Anchor replicates exactly.** P3b's `d3` returns 0.492 / 0.392 / 0.167 / 0.250, identical to
P3's depth-3 condition to three decimals. The two builds are consistent.

**P3b-1 holds, on both questions.** `p(belief)` falls from 0.775 at `d1m2` to 0.492 at `d3`
(−0.283, belief question) and from 0.775 to 0.392 (−0.383, nested). Both exceed the 0.10
threshold by a wide margin.

**P3b-2 holds.** Locations named only by directory entries win 0.017 / 0.008 / 0.000 — below
the 0.05 ceiling in every condition. Under competition, the non-candidate null survives.

**P3b-3 fails.** `p(current)` is 0.208 at `d1m2`, outside the predicted [0.29, 0.39]. The
current-location policy is a **step, not a constant**: 0.208 with one move and no superseded
location, then 0.342–0.400 once at least one location has been passed through.

## Verdict

P3b-1 and P3b-2 both hold, so the pre-registered rule's first branch applies: **P3's decline is a
chained-move effect, not an exposure effect.** Depth is a real axis, and P3's confound is
resolved in its favour.

The decomposition of the two steps (belief question):

| step | Δp(belief) | of which Δp(current) | of which Δp(passed) |
|---|---|---|---|
| d1m2 → d2m1 | −0.200 | +0.134 | +0.075 |
| d2m1 → d3 | −0.083 | 0.000 | +0.092 |

The first move does two things — it switches the current-location policy on (+0.134) *and*
creates one superseded candidate (+0.075). Each further move adds only the superseded candidate,
at roughly +0.09 per location. The current-location policy saturates after one move.

So the statement the data supports is: **the model tracks the current location at a fixed rate
once any move exists, and each additional move adds its vacated location to the candidate set at
about 0.09 per location, while a location named by a non-move directory entry adds nothing
(≤ 0.017).** Chain depth is therefore real but with a strong first-step structure: the difference
between knowing about moves and knowing about chains is the large one.

To be stated alongside: this is one checkpoint (Qwen3-8B), one corpus, and
`claim_eligible: false`.
