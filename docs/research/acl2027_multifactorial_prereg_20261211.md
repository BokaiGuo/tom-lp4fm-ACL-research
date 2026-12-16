# Multifactorial prompt set: pre-registered design and predictions

**Date:** 2026-12-11
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_multifactorial_promptset.py`
**Written before any row is built or scored.**

## Why a crossed set

Each probe so far changes one thing and holds the rest at the lattice default. That is the
right way to identify a single factor, but it cannot answer what happens when factors
interact — for example whether passive voice matters only when a second rival sentence is
also present, or whether the explicit licence instruction survives an elaborate move
sentence. This bank crosses the factors we have identified so every contrast can be
computed by filtering on the row labels.

## Factors

| Factor | Levels | What it changes |
|---|---|---|
| `voice_P` | active / passive | syntactic role of the placer |
| `voice_M` | active / passive | syntactic role of the mover |
| `voice_O` | active / passive | syntactic role of the reporter |
| `voice_T` | active / passive | syntactic role of the access statement |
| `difficulty` | plain / elaborate / reduced | clause count and length of the move sentence |
| `dest` | reality / other_agent / object / shared / none | which location the move names |
| `rivals` | 1 / 2 | candidate-naming sentences beyond the move sentence |
| `order` | move_first / move_last | position of the move sentence relative to the rivals |
| `access` | 0 / 1 | presence of the access sentence |
| `task` | std / mask | standard task line or explicit licence instruction |

`difficulty` has three levels: `plain` is the lattice sentence; `elaborate` adds a
temporal clause and a relative clause without adding a location; `reduced` drops the mover
entirely and keeps only the movement and the destination.

## Arms in this bank

| design | conditions | crosses |
|---|---|---|
| `voice` | 4 | `voice_P` × `voice_M` |
| `difficulty` | 3 | `difficulty` levels |
| `dest` | 5 | `dest` levels, including a non-candidate sharing the winning head noun |
| `rivals` | 4 | `rivals` × `order` |
| `access` | 3 | absent / active / passive access sentence |
| `voice_O` | 1 | passive report sentence |
| `task` | 1 | explicit licence instruction |
| `stress` | 1 | passive P, passive M, elaborate, two rivals, mask task |

22 conditions × 120 discovery worlds = **2,640 rows** per model. Rows per arm: voice 480,
dest 600, rivals 480, difficulty 360, access 360, stress 120, task 120, voice_O 120.

## Anchors and guards

- The `voice` arm's active/active row must reproduce the lattice `M1O0D0T0_target_first`
  prompt for the placement and move sentences; the build asserts the substring identity
  where the lattice row exists, and refuses otherwise.
- `dest = shared` must contain the non-candidate phrase that shares the winning candidate's
  head noun, and that phrase must be absent from every world's quadruple. Asserted at build.
- Candidate strings remain byte-identical across all conditions, and their token lengths are
  equal within a world by construction, so `microbatch 1` scoring with no length
  normalisation remains valid.
- Token counts are reported per condition. `elaborate` and `passive` are longer by design;
  any comparison between them and `plain`/`active` is reported with the token counts
  alongside, and a difference of more than 15% is flagged as length-confounded.

## Predictions

**P-M1 (voice).** For Qwen2.5-7B, `voice_P` and `voice_M` change the queried-belief rate by
at most 0.15 at `dest=reality`, `rivals=1`, `access=1`. Voice is expected to be inert.

**P-M2 (difficulty).** `elaborate` does not raise Qwen2.5-7B above `plain` by more than
0.15: adding clauses without adding a location should not repair the answer. `reduced`,
which removes the mover, may move it either way; reported without a directional prediction
because it changes what is presupposed about who acted.

**P-M3 (dest).** Reproduces the destination probe: `other_agent` and `object` displace the
answer toward the named candidate, `shared` and `none` do not (≥ 0.90).

**P-M4 (rivals × order).** With two rivals, the position of the move sentence matters more
than with one: `move_last` exceeds `move_first` for Qwen2.5-7B by at least 0.15, consistent
with the earlier recency effect.

**P-M5 (access × voice_T).** Neither the presence nor the voice of the access sentence
moves Qwen2.5-7B by more than 0.15. This is the strongest test of the "licensing statement
is inert" claim, because it varies both presence and construction.

**P-M6 (task).** The explicit licence instruction raises Qwen2.5-7B by at most 0.15, and
raises Qwen3-8B by at least 0.30 — the generation-ordered effect found in the directional
probe should survive in a crossed set.

**P-M7 (stress).** The combined condition (passive P, passive M, elaborate, two rivals,
mask task) is reported descriptively. No directional prediction: it is the condition in
which every factor pushes at once, and its role is to show whether the effects compose or
cancel.

**P-M8 (Phi).** Phi-3.5-mini stays at 1.000 in every condition of the `voice`, `difficulty`
and `access` arms. Any drop there indicates a construction artefact rather than an effect.

## What this set is for

It is not a new headline result. It is the bank on which the paper's robustness section
rests: every manipulation we have run is present in one file with factor labels, so a
reader can recompute any contrast, and interactions that the single-factor probes could not
see become visible.
