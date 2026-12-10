# Move-sentence probe: does naming a competing location cause the displacement?

**Date:** 2026-11-27. Written before any probe row is scored.
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.

## Question

The per-cell decomposition shows the move sentence drops Qwen's queried-belief winner
rate from 1.00 to 0.05-0.16, while Mistral and Phi stay at 0.97-1.00. The move
sentence in that design does two things at once: it asserts that the object moved, and
it names the new location (the reality candidate). This probe separates them.

## Design

Same 120 discovery worlds, same four candidates, same scoring contract
(`joint_terminated_candidate_ids`, sum of continuation log-probabilities, raw prompt,
microbatch 1). Only the move sentence changes. Three conditions:

| Condition | Move sentence | Names a candidate location | Names a location at all |
|---|---|---|---|
| A `std` | `After {q} left, {m} moved the {x} from the {QB} to the {RE}.` | yes (reality) | yes |
| B `norec` | `After {q} left, {m} moved the {x} from the {QB}, but the new location was not recorded.` | no | no |
| C `other` | `After {q} left, {m} moved the {x} from the {QB} to the {FIFTH}.` | no | yes |

`{FIFTH}` is a location phrase built from the corpus component vocabulary that appears
in no world's candidate quadruple. Token lengths of A, B and C are reported alongside
the results; if they differ by more than 15% the token-matched version is reported as a
separate condition rather than replacing these.

Also run: each condition with the access sentence `T` appended (`+T`), which is the
sentence that licenses the belief answer.

## Predictions

**P-M1.** Condition A reproduces the per-cell result: Qwen's queried-belief rate is
0.05-0.20, and Mistral and Phi are above 0.95.

**P-M2 (the decisive one).** Qwen's queried-belief rate in B is at least 0.70. If B
collapses to A's level, then the displacement is caused by *any* additional move
statement and not by a competing location; the source-competition account is wrong.

**P-M3.** Qwen's rate in C is at least 0.70 and within 0.15 of B. If C collapses while
B recovers, the cause is naming *any* location, not a candidate location.

**P-M4.** For Llama, Mistral and Phi, all three conditions stay above 0.60. Their
answer was already robust to the standard move sentence, so this is a check that the
probe did not introduce a new confound.

**P-M5.** Adding `T` raises Qwen's rate by at most 0.20 in every condition, consistent
with the per-cell result that the access sentence recovers little.

## What each pattern licenses

| Result | Reading |
|---|---|
| B and C recover, only A collapses | Naming a *candidate* location displaces the answer: source competition among the four licensed candidates |
| B recovers, C collapses | Naming *any* location displaces the answer: the effect is about a location being asserted, not about competition |
| B and C both collapse | Any additional move statement displaces the answer: not a location effect at all; the per-cell account needs revision |

## Prior to guard against

`reality` is unanchored in B and C (its location never appears in the text). Its score
there reflects only the prior and surface form. The winner distribution is therefore
reported in full for every condition, not just the queried-belief rate.

## Results (120 discovery worlds, 720 rows per model)

Queried-belief winner rate:

| Condition | Qwen2.5-7B | Llama-3.2-3B | Mistral-7B | Phi-3.5-mini | Mean prompt tokens |
|---|---|---|---|---|---|
| A `std` | **0.150** | 0.867 | 0.975 | 1.000 | 71.9 |
| A `std` +T | 0.275 | 0.625 | 0.983 | 1.000 | 87.3 |
| B `norec` | **1.000** | **1.000** | **1.000** | **1.000** | 75.4 |
| B `norec` +T | 1.000 | 1.000 | 1.000 | 1.000 | 90.8 |
| C `other` | **1.000** | **1.000** | **1.000** | **1.000** | 71.4 |
| C `other` +T | 1.000 | 1.000 | 1.000 | 1.000 | 86.8 |

Winner distributions, Qwen: `std` queried_belief 0.15 / reality 0.85; `std+T` 0.275 /
0.725; all four B and C conditions queried_belief 1.00.

Condition A reproduced the lattice P+M cell byte for byte in 120 of 120 worlds, so the
baseline is the same measurement, not a re-implementation.

### Predictions

| Prediction | Result |
|---|---|
| P-M1: A reproduces the per-cell result | **held** (Qwen 0.150, Mistral 0.975, Phi 1.000) |
| P-M2: Qwen recovers to ≥ 0.70 in B | **held** (1.000) |
| P-M3: Qwen ≥ 0.70 in C and within 0.15 of B | **held** (1.000 vs 1.000) |
| P-M4: other models above 0.60 in all conditions | **held** (lowest is Llama `std+T` 0.625) |
| P-M5: `T` raises Qwen by at most 0.20 | **held** (+0.125; for Llama it *lowers* 0.242) |

### What the pattern licenses

The table corresponds to the first row of the interpretation table: **naming a
*licensed candidate* location displaces the answer; asserting a move or naming a
non-candidate location does not.** Specifically:

- Removing the destination entirely restores Qwen from 0.150 to 1.000, and raises Llama
  from 0.867 to 1.000. Merely asserting that the object moved, with no new location, is
  harmless.
- Naming a location that is not among the four candidates ("amber cabinet", which appears
  in no world's quadruple and in none of the 3,480 lattice prompts) also leaves the
  answer at 1.000 in every model, at the same token count as A (71.4 vs 71.9).
- So the displacement is not caused by an extra sentence, by a longer prompt, or by the
  mention of a place. It is caused by another *licensed candidate* entering the
  competition.

This pins the level at which the effect lives: competition among the four licensed
candidates during scoring. It does not identify a neural mechanism — that remains open
after three failed interventions.
