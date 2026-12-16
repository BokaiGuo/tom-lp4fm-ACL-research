# Per-cell decomposition: what actually displaces the answer

**Date:** 2026-11-27
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Source data:** `results/acl2027/source_lattice_pilot_20261126/{,validation/,locked_test/}{model}/scores.jsonl`
and the matching `runs/acl2027_source_lattice_pilot_20261126/{,validation/,locked_test/}/lattice.jsonl`.

## Why this analysis was needed

The earlier summary said "mention dominates". That was wrong, and this analysis shows
why. In the full record the queried-belief location is the **most-mentioned** candidate
(twice: placement and move sentences) and also the **earliest**. So an earlier
calculation reported P(picks most-mentioned) exactly equal to accuracy for all four
models — but that equality is an artifact of queried_belief being both correct *and*
most-mentioned. Mention-following cannot be distinguished from answering correctly in
the full cell.

What separates the two is the per-cell decomposition: hold the world fixed and add one
source sentence at a time.

## Result: the queried-belief winner rate per cell

Cells are given as `M` (move sentence), `O` (other-agent sentence), `D` (object
sentence), `T` (access sentence). The placement sentence is always present. Values are
the share of worlds whose winner is the queried belief, `target_first` order.

### Discovery (120 worlds)

| Cell | Qwen2.5-7B | Llama-3.2-3B | Mistral-7B | Phi-3.5-mini |
|---|---|---|---|---|
| placement only | **1.00** | **1.00** | **1.00** | **1.00** |
| + move | 0.15 | 0.87 | 0.97 | 1.00 |
| + access | 0.28 | 0.62 | 0.98 | 1.00 |
| + other-agent | — | — | — | — |
| + object | — | — | — | — |
| full record | 0.13 | 0.47 | 0.84 | 0.88 |

### Validation (60 worlds)

| Cell | Qwen | Llama | Mistral | Phi |
|---|---|---|---|---|
| placement only | 1.00 | 1.00 | 1.00 | 1.00 |
| + move | 0.05 | 0.88 | 1.00 | 1.00 |
| + other-agent | 0.10 | 0.75 | 0.77 | 1.00 |
| + object | 0.22 | 0.93 | 0.90 | 0.98 |
| + access | 0.15 | 0.75 | 0.98 | 1.00 |

### Locked test (180 worlds)

| Cell | Qwen | Llama | Mistral | Phi |
|---|---|---|---|---|
| placement only | 1.00 | 1.00 | 1.00 | 1.00 |
| + move | 0.16 | 0.84 | 0.99 | 1.00 |
| + other-agent | 0.21 | 0.51 | 0.91 | 0.99 |
| + object | 0.29 | 0.93 | 0.92 | 0.96 |
| + access | 0.30 | 0.62 | 0.99 | 1.00 |

## What this establishes

1. **Every model reads the placement correctly.** With only the placement sentence the
   queried-belief location wins in 12 of 12 model-by-split cells, at exactly 1.00. This
   is not a reading failure and it is not a prior effect.

2. **The move sentence is what breaks Qwen.** Adding it drops the queried-belief winner
   rate from 1.00 to 0.05-0.16 in all three splits. The same sentence leaves Mistral at
   0.97-1.00 and Phi at 1.00. So the displacement is a *source-competition* effect
   concentrated in one checkpoint, not a property of the task.

3. **The access sentence barely recovers it, and in Llama it hurts.** For Qwen it moves
   0.16 to 0.30 on the locked test — a partial recovery at best. For Llama it moves
   0.84 to 0.62. The sentence that makes the belief answer licit is the one the models
   use least.

4. **The other-agent sentence costs Llama the most.** Llama falls from 0.84 to 0.51
   when it is added, matching the other-agent capture seen in earlier work. Qwen's
   full-record drop to 0.13 combines reality capture (from the move) and other-agent
   capture.

## Consequence for the framing

The defensible claim is not about mention frequency or recency. It is:

> With the belief-relevant sentence alone, every checkpoint answers correctly. Adding a
> sentence that states a competing location displaces the answer, and the size of that
> displacement is a property of the checkpoint (near-total in Qwen, absent in Phi) and
> replicates across three disjoint splits. The sentence that licenses the belief answer
> recovers little of it.

That is a statement about source competition during scoring, supported by a controlled
per-cell design, and it no longer depends on any claim about counting or position.

## Open

- Order (rival-first) is not shown in these tables; the earlier numbers showed a large
  Qwen order effect (+6.26 nats on the margin) that this per-cell view does not
  summarise. Both should be reported.
- No mechanism result: three interventions failed their controls (see
  `acl2027_followup_arms_verdict_20261127.md`).
