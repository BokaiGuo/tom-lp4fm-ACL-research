# Directional mask probe: pre-registered predictions (before scoring)

**Date:** 2026-12-09
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_mask_direction_probe.py`
**Written before any row of this probe is scored.**

## Why a second probe

The first mask probe (`acl2027_mask_probe_prereg_20261209.md`) could not separate two
accounts of its own result. Qwen rose 0.150 → 0.542 under a licensing instruction, but a
model that simply prefers the queried-belief candidate when addressed with a careful
instruction would rise too. Llama *fell* 0.867 → 0.525 while its winners shifted toward
`reality`, which is what a mis-bound referent looks like, not what a mask looks like.

A one-sided instruction cannot tell these apart. A two-sided one can.

## Design

Same 120 discovery worlds, same four candidates, same scoring contract. Only the task line
changes:

| Condition | Task line |
|---|---|
| `std` | `Answer the final question with one location phrase only.` (verbatim) |
| `mask_belief` | `std` + `She did not observe the move, so only her own placement counts.` |
| `mask_reality` | `std` + `She did observe the move, so the later location is what she knows.` |
| `mask_len` | `std` + a length-matched neutral instruction with no licensing content |

`mask_belief` and `mask_reality` are matched in structure and length and differ only in
polarity. Cells: `PM` and `FULL`. 8 prompts per world, 960 rows per model.

**Identity check.** `std × PM` must reproduce the lattice `M1O0D0T0_target_first` prompt
byte for byte; the build refuses otherwise.

## Predictions

**P-D1.** `std × PM` reproduces the per-cell baseline: Qwen 0.150, Llama 0.867,
Mistral 0.975, Phi 1.000.

**P-D2 (decisive).** In every model, `QB(mask_belief) > QB(mask_reality)` on cell `PM`.
A two-sided instruction that does not move the two conditions apart is not supplying a
mask; it is supplying a preference.

**P-D3.** Qwen `mask_belief − mask_reality ≥ 0.30`. This is the number that would license
"the licence relation is computable from an instruction".

**P-D4.** Llama's first-probe anomaly resolves: `mask_belief × PM` is at least its `std`
value, and `mask_reality × PM` is below it. If instead Llama stays near 0.52 in both,
the first-probe decline was a stable mis-binding, not a mask.

**P-D5.** `mask_len × PM` is within 0.10 of `std × PM` in every model (the control carries
no direction and should do nothing).

## What each pattern licenses

| Result | Reading |
|---|---|
| Conditions diverge, Qwen margin ≥ 0.30 | The mask is computable from an instruction and the first probe's recovery was a mask |
| Conditions diverge but Qwen margin < 0.30 | Direction is followed, magnitude is not — the mask is partly computable |
| Both conditions answer `queried_belief` | The first probe measured a fixed candidate bias; no mask claim is available |
| Both conditions answer `reality` | The instruction is bound to `reality` regardless of polarity; the model reads the polarity backwards |
| Divergence only on `PM`, none on `FULL` | Instruction works on a single competing sentence but not under multi-source competition |

## Guard

The two instructions state opposite facts. A model that ignores their content and answers
from the record will show no divergence, which is the correct null. A model that follows
only the *tone* of "be explicit" will also show no divergence, since both conditions share
it. Divergence therefore cannot be produced by tone, length, or general instruction
following.

---

## Results (960 rows per model)

Queried-belief winner rate, cell `PM` / cell `FULL`:

| Model | `std` | `mask_belief` | `mask_reality` | `mask_len` |
|---|---|---|---|---|
| Qwen2.5-7B | 0.150 / 0.133 | **0.117** / 0.100 | **0.075** / 0.083 | 0.175 / 0.117 |
| Llama-3.2-3B | 0.867 / 0.475 | **0.875** / 0.658 | **0.917** / 0.825 | 0.992 / 0.792 |
| Mistral-7B | 0.975 / 0.842 | **0.933** / 0.675 | **0.783** / 0.508 | 1.000 / 0.975 |
| Phi-3.5-mini | 1.000 / 0.875 | **1.000** / 0.908 | **1.000** / 0.750 | 1.000 / 0.992 |

Winner distributions are two-way (queried_belief vs reality) in every cell.

| Prediction | Result |
|---|---|
| P-D1 `std × PM` reproduces the baseline | **held** exactly |
| P-D2 `QB(mask_belief) > QB(mask_reality)` in every model | **failed** (Llama reversed 0.875 < 0.917; Phi tied 1.000 = 1.000) |
| P-D3 Qwen margin ≥ 0.30 | **failed**, decisively (0.042) |
| P-D4 Llama `mask_belief` ≥ `std` and `mask_reality` < `std` | **partly** (0.875 ≥ 0.867 holds; 0.917 < 0.867 does not) |
| P-D5 `mask_len` within 0.10 of `std` | **partly** (Qwen, Mistral, Phi hold; Llama 0.992 vs 0.867 differs by 0.125) |

### Verdict for the four frozen models

**The instruction does not supply a mask.** In Qwen the two polarities differ by 0.042 —
the positive instruction does nothing (0.117 against a baseline of 0.150) while the
negative one barely moves it. In Llama the polarity is reversed: telling the model that
she *did* observe the move makes it answer the belief location *more* often (0.917), which
is the opposite of what the sentence asserts.

The more consequential result is what this does to the first probe. Its licensing
instruction read "State only what the queried agent herself believes: a location she could
not have observed must play no part in the answer" and produced 0.542 for Qwen. The
present instruction says the same thing in plainer words and produces 0.117. Both differ
from their length-matched controls, so this is not length. The 0.542 was therefore
**wording-specific**, not a mask: the first sentence evidently cues "answer about belief"
in a way the second does not, and the directional probe shows it does not encode the
licence relation either way.

**Consequence.** The tensor-logic reading — that the failure is a missing step function
which an instruction can restore — is not supported by the four frozen models. The first
probe's partial recovery is withdrawn as evidence for it. What survives for them is
narrower: an explicit statement of the licence rule changes Qwen's answer substantially
under one phrasing, does nothing under a synonymous one, is inert for Mistral and Phi, and
inverts for Llama. That is a phrasing-sensitivity result.

### Qwen3-8B: the first model where the polarity separates

Added 2026-12-10 (post-freeze exploratory model, `qwen3_8b_instruct`).

| Condition | QB rate (PM) | winners (PM) | tokens |
|---|---|---|---|
| `std` | 0.508 | queried_belief 0.508 / reality 0.492 | 71.9 |
| `mask_belief` | **0.533** | 0.533 / 0.467 | 85.9 |
| `mask_reality` | **0.008** | 0.008 / 0.992 | 86.9 |
| `mask_len` | 0.908 | 0.908 / 0.092 | 98.9 |

Cell `FULL`: `std` 0.608, `mask_belief` 0.650, `mask_reality` 0.417.

The two polarities differ by **0.525**, far above the pre-registered 0.30, and in the
intended direction. `mask_reality` drives the belief answer to 0.008 — the model follows
the licence relation when it is stated and reverses when the opposite is stated. This is
P-D2 and P-D3 held, for this model only.

Two caveats keep this from being a clean "the mask is computable" result:

1. **The neutral control is not neutral for this model.** `mask_len` raises the belief
   rate to 0.908, above every licensing condition. Qwen3-8B is strongly affected by an
   added instruction of any content, so instruction salience and licence content are both
   active. The directional contrast survives this because `mask_belief` and `mask_reality`
   are matched in length (85.9 vs 86.9 tokens) and differ only in polarity; the `mask_len`
   comparison does not.
2. **The baseline is only half-displaced.** `std` is 0.508, not Qwen2.5's 0.150. So there
   is less failure to repair, and the comparison is not on equal footing with the frozen
   panel.

### Revised claim

The licence instruction's effect is a property of the checkpoint, and it is *ordered by
generation within the Qwen family*: Qwen2.5-7B shows no directional effect (0.042),
Qwen3-8B shows a large one (0.525). The four frozen models cannot supply the mask from an
instruction; the post-freeze model can. Whether that reflects a capability change or a
difference in instruction tuning is not identifiable from these four models, and no claim
of that kind is made.
