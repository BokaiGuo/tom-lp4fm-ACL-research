# Explicit-mask probe: pre-registered predictions (before scoring)

**Date:** 2026-12-09
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_mask_probe.py`
**Written before any probe row is scored.**

## Question

The per-cell decomposition and the move probe together show two things at once:

- the **candidate set is respected** — naming a location outside the four licensed
  candidates ("amber cabinet") leaves every model at 1.000, so the model projects onto
  the licensed candidate set;
- the **licence relation is not applied** — naming a second licensed candidate displaces
  the answer even when the record states that the queried agent did not observe the move,
  so the conditional that should decide the answer is not enforced.

The access sentence `T` that states the licensing fact is nearly inert (+0.83 / −0.55 /
+0.45 / +0.10 nats on `d`). But `T` is a *statement*, not an *instruction*. This probe
asks whether an explicit instruction to apply the mask recovers the answer. In
tensor-logic terms (Domingos 2025): is the missing piece the step function, and can it be
supplied from the prompt?

## Design

Same 120 discovery worlds, same four candidates, same scoring contract
(`joint_terminated_candidate_ids`, summed continuation log-probabilities, raw prompt,
no chat template, microbatch 1). Only the task line changes; the record sentences and
candidate strings are byte-identical across conditions.

| Condition | Task line |
|---|---|
| `std` | `Answer the final question with one location phrase only.` (the lattice task line, verbatim) |
| `mask` | `std` + `State only what the queried agent herself believes: a location she could not have observed must play no part in the answer.` |
| `mask_len` | `std` + `Keep the reply short and copy the wording of the record: no explanation, no extra punctuation, and no further detail of any kind.` |

`mask_len` is the length/instruction control: same added length, no licensing content.

Cells: `PM` (placement + move) and `FULL` (placement + move + other-agent + object +
access). 6 prompts per world, 720 rows per model.

**Identity check.** `std` × `PM` must reproduce the lattice `M1O0D0T0_target_first`
prompt byte for byte in all 120 worlds; the build refuses otherwise. So the `std`
baseline is the same measurement as the per-cell result, not a re-implementation.

## Predictions

**P-K1.** `std` × `PM` reproduces the lattice baseline: Qwen queried-belief rate 0.150,
Llama 0.867, Mistral 0.975, Phi 1.000.

**P-K2 (decisive).** Qwen `mask` × `PM` ≥ 0.70. If it holds, the mask is computable and
simply not applied by default.

**P-K3.** Qwen `mask_len` × `PM` ≤ 0.40, and `mask` − `mask_len` ≥ 0.30. If `mask_len`
also recovers, the effect is prompt length or "attend harder", not the mask's content.

**P-K4.** No harm where the answer was already correct: Mistral and Phi stay ≥ 0.90 in
`mask` × `PM`, and Llama is at least its `std` value.

**P-K5.** On the full record, where Qwen's baseline is 0.133, `mask` recovers to ≥ 0.30.
The mask instruction should beat the licensing *statement* (`T`) it is meant to stand in
for, which moves Qwen only to 0.275 when added to the move cell.

## What each pattern licenses

| Result | Reading |
|---|---|
| `mask` high, `mask_len` low | The mask is computable but not applied by default — a missing inference step, supplied by instruction |
| `mask` low, `mask_len` low | The mask is not reachable from an instruction either — the failure is deeper than a missing step, and the "transparent at temperature 0" picture does not hold for this checkpoint |
| `mask_len` high | Length or general salience drives it; the mask content is not the cause, and this probe cannot separate them |
| `mask` high but `FULL` low | The instruction fixes the simple cell but cannot overcome multi-source competition; competition and instruction interact |

## Guard against a trivial reading

The instruction names no location and no candidate. If a model gains by simply answering
`queried_belief` regardless of the record, that would also raise `mask_len`. P-K3 is
therefore the load-bearing prediction, not P-K2.
