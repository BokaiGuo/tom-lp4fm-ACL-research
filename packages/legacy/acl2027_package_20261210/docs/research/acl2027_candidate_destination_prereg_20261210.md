# Candidate-destination probe: pre-registered predictions (before build and scoring)

**Date:** 2026-12-10
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_candidate_destination_probe.py`
**Written before any row of this probe is built or scored.**

## Why

The non-candidate overlap probe returned a clean null: on all five checkpoints a move
sentence naming a location that is *not* in the candidate set leaves the answer at 1.000,
including when that location shares the head noun of the candidate that otherwise wins
(`shared` = 1.000 in five of five, against `std` = 0.150 / 0.867 / 0.975 / 1.000 / 0.508).

That rules out lexical overlap as the driver, but every condition tested so far confounds
two things: in `std` the destination is both *a candidate* and *specifically the reality
candidate*, which is the string that wins. This probe separates them.

## Design

Same 120 discovery worlds, same four candidates, same scoring contract. Only the
destination in the move sentence changes:

| Condition | Destination | Relation to `reality` |
|---|---|---|
| `std` | the `reality` candidate | is `reality` |
| `dest_other` | the `other_agent` candidate | a different candidate |
| `dest_obj` | the `object_distractor` candidate | a different candidate |

Each with and without the access sentence `T`. 720 rows per model.

`std` must reproduce the lattice `M1O0D0T0_target_first` prompt byte for byte; the build
refuses otherwise.

## Predictions

**P-C1.** `std` reproduces the per-cell baseline exactly (0.150 / 0.867 / 0.975 / 1.000 /
0.508).

**P-C2 (decisive).** If competition operates over the candidate set as a whole, naming a
different candidate displaces the answer toward **that** candidate: the queried-belief
rate falls below the `std` value on Qwen2.5-7B (≤ 0.40) and the winner is the named
candidate more often than `reality`.

**P-C3 (the alternative).** If the effect is specific to naming the `reality` string, then
under `dest_other` and `dest_obj` the winner is still `reality` more often than the named
candidate — i.e. the answer moves toward `reality` even though `reality` is not mentioned.

**P-C4.** For Mistral and Phi, whose `std` is already ≥ 0.95, any condition may stay high;
the discriminating statistic there is the winner distribution, not the queried-belief rate.

## The discriminating statistic

The gate is not the queried-belief rate alone but
**P(winner = the named candidate) − P(winner = reality)** under `dest_other` and
`dest_obj`. P-C2 predicts a positive difference; P-C3 predicts a negative one.

## What each outcome licenses

| Result | Reading |
|---|---|
| Named candidate wins | Competition is over the licensed candidate set; "a competing candidate displaces the answer" is the right sentence, and it is now separated from "reality is mentioned" |
| `reality` still wins | The displacement is specific to the reality string, not to competition among candidates; the paper's central sentence must be narrowed accordingly |
| Neither wins / queried-belief stays | Naming a non-reality candidate is inert; the effect requires naming the *losing* candidate's competitor, which would be a distinct finding again |

All three are informative, which is why this is worth one condition.
