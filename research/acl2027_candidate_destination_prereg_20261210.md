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

---

## Results (720 rows per model, five checkpoints)

Winner distribution per condition, no access sentence:

| Model | Condition | named candidate | reality | queried_belief |
|---|---|---|---|---|
| Qwen2.5-7B | `std` | 0.850 (`reality`) | 0.850 | 0.150 |
| | `dest_other` | **0.858** (`other_agent`) | **0.000** | 0.142 |
| | `dest_obj` | **0.850** (`object_distractor`) | **0.000** | 0.150 |
| Llama-3.2-3B | `std` | 0.133 | 0.133 | 0.867 |
| | `dest_other` | 0.150 | 0.000 | 0.850 |
| | `dest_obj` | 0.167 | 0.000 | 0.833 |
| Mistral-7B | `std` | 0.025 | 0.025 | 0.975 |
| | `dest_other` | 0.025 | 0.000 | 0.975 |
| | `dest_obj` | 0.000 | 0.000 | 1.000 |
| Phi-3.5-mini | all | 0.000 | 0.000 | 1.000 |
| Qwen3-8B | `std` | 0.492 (`reality`) | 0.492 | 0.508 |
| | `dest_other` | **0.475** (`other_agent`) | **0.000** | 0.525 |
| | `dest_obj` | **0.575** (`object_distractor`) | **0.000** | 0.425 |

| Prediction | Result |
|---|---|
| P-C1 `std` reproduces the baseline | **held** exactly |
| P-C2 naming a different candidate displaces toward it (Qwen2.5 ≤ 0.40 QB, named > reality) | **held** — QB 0.142/0.150, named 0.85+ |
| P-C3 displacement is specific to naming `reality` | **failed** — `reality` receives 0.000 votes in both non-`std` conditions, in every model |
| P-C4 Mistral/Phi stay high | **held** (0.975–1.000) |

### Verdict

**The displacement follows whichever licensed candidate the move sentence names.** In
Qwen2.5 the winner is `other_agent` 0.858 of the time when the move names it, and
`object_distractor` 0.850 when the move names that; `reality` is never chosen. Qwen3-8B
behaves the same way (0.475 and 0.575). Llama shows the same ordering at a third of the
magnitude. Phi never moves.

This corrects a description used throughout our earlier documents. The effect is **not
"reality capture"**: it is not that mentioning the current location pulls the answer
toward reality. It is that **the destination of the move sentence becomes the answer**,
whatever candidate that destination is, provided it is in the scored candidate set. The
earlier "reality capture" wording was an artefact of the move sentence always naming
`reality` in the lattice.

### What this leaves

The behavioural rule is now: *answer = the candidate named as the move destination*;
non-candidates are ignored; the licence relation (`she did not observe the move`) is
ignored unless stated as an instruction, and only Qwen3-8B follows it. That is a
recency-plus-candidate-membership rule, not a belief-attribution rule, and it is a
cleaner and more falsifiable statement than the one we had.

It also raises the obvious next question: is the winner determined by the *last* candidate
mention, or specifically by the move sentence? The lattice's order manipulation
(`rival_first`) and a direct test with two candidate-naming sentences in both orders would
separate "last mention wins" from "the move sentence wins". The order effect already
measured (+6.26 nats for Qwen when rivals precede the target) points at position, but it
does not settle it.
