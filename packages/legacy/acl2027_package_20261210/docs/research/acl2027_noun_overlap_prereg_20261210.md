# Non-candidate overlap probe: pre-registered predictions (before scoring)

**Date:** 2026-12-10
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_noun_overlap_probe.py` (to be created)
**Written before any row of this probe is built or scored.**

## Why this probe exists

The move probe showed that removing the destination restores the answer (Qwen2.5 0.150 →
1.000) and that naming a location outside the four candidates ("amber cabinet") also
restores it (1.000). We read that as "only a licensed candidate displaces the answer".

That reading has a confound. Every candidate quadruple in this corpus is near-homogeneous
or fully heterogeneous in its head noun, so a phrase absent from all quadruples necessarily
differs in head noun too. The control therefore changed two things at once — candidatehood
and lexical overlap. Shi et al. (2023) show that lexical overlap with the original problem
is a first-order driver of distractor interference, so the existing result cannot separate
the two accounts.

## Design

Same 120 discovery worlds, same four candidates, same scoring contract
(`joint_terminated_candidate_ids`, summed continuation log-probabilities, raw prompt,
no chat template, microbatch 1). Only the destination in the move sentence changes.
Four conditions, each with and without the access sentence `T`:

| Condition | Destination | Candidate | Head noun |
|---|---|---|---|
| `std` | the `reality` candidate | yes | equals `reality`'s head noun by construction |
| `norec` | none ("the new location was not recorded") | — | — |
| `other` | non-candidate, different head noun from all four candidates | no | no overlap |
| `shared` | non-candidate, **same head noun as the `reality` candidate** | no | overlaps `reality` |

Phrase construction, fixed in advance:

- head noun of a phrase = its last whitespace-separated token;
- `shared` = (an adjective not used by any candidate in this world) + (`reality`'s head noun);
- `other` = (an adjective not used by any candidate in this world) + (a noun that is not
  the head noun of any of the four candidates);
- both phrases must be absent, lowercased, from every rendered lattice prompt and from the
  world's own quadruple; if the first draw is taken, the next vocabulary item is tried.

`other` and `shared` are both non-candidates of the same surface shape (adjective + noun),
so the only intended difference between them is head-noun overlap with the competitor that
actually wins in `std`.

**Identity check.** `std` without `T` must reproduce the lattice `M1O0D0T0_target_first`
prompt byte for byte in all 120 worlds; the build refuses otherwise.

960 rows per model (120 worlds × 4 conditions × 2 tail settings).

## Predictions

**P-N1.** `std` reproduces the per-cell baseline: Qwen2.5-7B 0.150, Llama 0.867,
Mistral 0.975, Phi 1.000, Qwen3-8B 0.508.

**P-N2 (decisive).** If lexical overlap drives the competition, `shared` collapses toward
`std` for Qwen2.5-7B: queried-belief rate ≤ 0.50, and `other − shared` ≥ 0.30.

**P-N3 (the null that refutes it).** If candidatehood and not overlap is what matters,
`shared` stays at ≥ 0.90 and stays within 0.10 of `other`.

**P-N4.** Token counts: `other` and `shared` phrases are matched in length by construction
(two words each). If their prompt token counts differ by more than 10% under any
tokenizer, the condition is reported as token-confounded and the prediction is suspended
rather than reinterpreted.

**P-N5.** Models whose `std` baseline is already ≥ 0.95 (Mistral, Phi) must stay ≥ 0.90 in
every condition; a drop there would indicate the probe introduced a new confound rather
than measuring overlap.

## What each outcome licenses

| Result | Reading |
|---|---|
| `shared` collapses, `other` does not | Lexical overlap with the competing candidate, not licensing, drives displacement. The "licensed candidate" reading of the move probe is refuted. |
| `shared` and `other` both stay high | Candidatehood is what matters; the move-probe reading survives, and lexical overlap is ruled out as the driver. |
| Both collapse | Any non-candidate destination displaces; the move probe's null was an artefact of that particular phrase, and the three-way interpretation table needs revision. |
| Only `std` collapses | Replicates the move probe with a better control; the licensed-candidate account is strengthened rather than weakened. |

## Guard

`shared` names a location that is *not* `reality` — it merely shares a head noun. So a
shift toward `reality` in this condition cannot be explained by the phrase being read as
the answer; it can only be explained by overlap with the `reality` string.

## Consequence

If P-N2 holds, the paper's central sentence changes from "a competing licensed candidate
displaces the answer" to "a lexically overlapping location displaces the answer, whether
or not it is a candidate". That is a weaker claim about licensing but a stronger claim
about the mechanism, and it would be pre-registered before the data exist.

---

## Results (Qwen2.5-7B and Llama-3.2-3B scored; Mistral, Phi, Qwen3-8B pending)

Queried-belief winner rate, no access sentence:

| Model | `std` (candidate) | `norec` (no destination) | `other` (non-candidate, other noun) | `shared` (non-candidate, reality's noun) |
|---|---|---|---|---|
| Qwen2.5-7B | 0.150 | 1.000 | 1.000 | **1.000** |
| Llama-3.2-3B | 0.867 | 1.000 | 1.000 | **1.000** |

With the access sentence, every condition is 1.000 except `std` (0.275 and 0.625).

Prompt token counts: `std` 71.9, `other` 71.5, `shared` 71.9 — matched, so the null is not a
length artefact.

| Prediction | Result |
|---|---|
| P-N1 `std` reproduces the baseline | **held** exactly |
| P-N2 `shared` collapses toward `std` (≤ 0.50, margin ≥ 0.30) | **failed** — `shared` = 1.000, margin 0.000 |
| P-N3 `shared` ≥ 0.90 and within 0.10 of `other` | **held** (both 1.000) |
| P-N4 token matching | satisfied (0.4 token difference) |
| P-N5 Mistral/Phi stay ≥ 0.90 | pending |

### Verdict

**H2 (surface-form competition driven by lexical overlap) is refuted in its strong form.**
A location phrase that is not in the candidate set does not displace the answer even when
it shares the head noun of the candidate that otherwise wins. The move probe's
interpretation survives the control it was missing: what matters is membership in the
scored candidate set, not lexical similarity to the winning string.

### What this still does not separate

`std` names `reality` — so "names any candidate" and "names the candidate that wins" are
still confounded in every condition tested so far. The missing condition is a move
sentence whose destination is a *different* licensed candidate (`other_agent` or
`object_distractor`). Two outcomes are distinguishable and both are informative:

- if the answer moves toward that named candidate, competition is over the candidate set
  as a whole;
- if the answer still moves toward `reality`, the effect is specific to naming the
  reality string, and the "candidate competition" reading needs narrowing to "reality
  mention".

This is one further condition on the same 120 worlds and should be pre-registered before
it is scored.
