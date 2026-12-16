# Current state of evidence (2026-12-09)

Supersedes `acl2027_evidence_state_20261127.md`. One page, so the project's claims do not
drift from what has actually been measured. Everything below is exploratory
(`real_data_exploratory_pilot`), not claim-eligible. The locked test has never been scored
for the mainline banks.

## Established

### 1. Arbitration failure (three splits, pre-registered, P1–P5 all held)

Models answer direct per-source questions correctly and then select a different source for
the belief question. Qwen 0.64 / 0.58 / 0.58 across discovery / validation / locked test;
Llama 0.33 / 0.18 / 0.30; Mistral 0.11 / 0.18 / 0.08; Phi 0.05 / 0.03 / 0.05.

### 2. Per-cell decomposition (three splits)

Placement-only is exactly 1.00 in 12 of 12 model-by-split cells. Adding the move sentence
drops Qwen to 0.05–0.16 in every split while Mistral and Phi stay at 0.97–1.00. The access
sentence recovers little (Qwen 0.16 → 0.30 on the locked test) and costs Llama 0.22.

### 3. Move probe: displacement requires a competing *licensed candidate*

Removing the destination restores Qwen 0.150 → 1.000; naming a non-candidate location
("amber cabinet", token-matched 71.4 vs 71.9) leaves every model at 1.000. So the model
projects onto the candidate set correctly but does not apply the licence relation.

### 4. Gate A1: consistent demonstrations beat controls (new, 2026-12-09)

Validation-evaluated, discovery-fitted, 8,562 rows per model.

| Model | consistent − shuffled | consistent − irrelevant | A1 |
|---|---|---|---|
| Qwen2.5-7B | +0.252 [+0.197, +0.309] | +0.558 [+0.473, +0.645] | pass |
| Llama-3.2-3B | +0.147 | +0.103 | pass |
| Mistral-7B | +0.457 | +0.177 | pass |
| Phi-3.5-mini | +0.475 | −0.047 [−0.091, −0.009] | fail |

### 5. Gate C1: transfer to the held-out symbolic representation

Transfers for Qwen (held-out +0.296, +0.624) and Mistral; not for Llama; not evaluated for
Phi (A1 failed).

### 6. Explicit-mask probe: the licensing instruction is content-specific but directionally heterogeneous

`mask` vs a length-matched neutral instruction, cell PM: Qwen2.5 0.542 vs 0.175; Llama 0.525
vs 0.992; Mistral 0.983 vs 1.000; Phi 0.917 vs 1.000. Content matters in all four; the
sign of the effect differs across checkpoints. The two-sided probe then showed that the
four frozen models do not follow the licence polarity (margins +0.042, −0.042, +0.150,
0.000), while Qwen3-8B does (+0.525).

### 7. The displacement follows whichever candidate is named, not reality

Candidate-destination probe, 720 rows per model, no access sentence:

| Model | `std` (names reality) | `dest_other` (names other-agent) | `dest_obj` (names object) |
|---|---|---|---|
| Qwen2.5-7B | reality 0.850 | **other_agent 0.858**, reality **0.000** | **object 0.850**, reality **0.000** |
| Llama-3.2-3B | reality 0.133 | other_agent 0.150, reality 0.000 | object 0.167, reality 0.000 |
| Mistral-7B | reality 0.025 | 0.025, reality 0.000 | 0.000, reality 0.000 |
| Phi-3.5-mini | 0.000 | 0.000 | 0.000 |
| Qwen3-8B | reality 0.492 | **other_agent 0.475**, reality **0.000** | **object 0.575**, reality **0.000** |

The winner is the candidate the move sentence names, whatever it is; `reality` receives
zero votes when it is not the named one. This corrects the "reality capture" wording used
in earlier documents — it was an artefact of the move sentence always naming `reality` in
the lattice. The behavioural rule is *answer = the named candidate*, and non-candidates do
not enter.

### 8. P0: free generation versus suffix scoring (Qwen3-8B, 360 prompts)

The same prompts were both greedy-decoded (16 tokens, no chat template) and suffix-scored in
one forward pass, so the two read-outs share the exact prompt and candidate set.

| Cell | generation acc. | suffix acc. | agreement |
|---|---|---|---|
| placement only | 1.000 | 1.000 | 1.000 |
| placement + move | 0.308 | 0.508 | 0.733 |
| full record | 0.367 | 0.608 | 0.575 |

Every output mapped to one of the four candidates; no echo and no gibberish in this arm.

**Reading.** The baseline agrees perfectly, so the interface is not distorting the easy cell.
In the cells where the effect lives the two read-outs disagree on 27–42% of worlds, and the
disagreement is one-sided: when they differ, generation answers `reality` while the suffix
scorer answers the belief candidate, 28 versus 4 times on placement+move (25 versus 9 on the
full record). So free generation is **more** displaced than suffix scoring, not less.

Two consequences. First, the phenomenon survives the interface check — it is not an artefact
of a closed candidate set. Second, every ToM magnitude in this project is readout-specific:
under R4's 0.80 threshold the suffix-scored figures must be labelled logit-readout-specific,
and the paper should report generation as the primary number for this arm or report both.

### 9. P0 destination variant: generation follows the named candidate (Qwen3-8B)

Same prompts as the destination probe, both read-outs in one pass, 120 worlds per condition.

| Condition | p(named) generation | p(named) suffix | p(reality) generation | p(reality) suffix | agreement |
|---|---|---|---|---|---|
| `std` (names reality) | 0.692 | 0.492 | 0.692 | 0.492 | 0.733 |
| `dest_other` (names other-agent) | **0.650** | 0.475 | **0.000** | **0.000** | 0.708 |
| `dest_obj` (names object) | **0.683** | 0.575 | **0.000** | **0.000** | 0.758 |

The central claim survives the interface check. In free generation the answer moves to the
named candidate (0.650 and 0.683) and `reality` receives **exactly zero** votes when it is
not the named one — the same qualitative result as the suffix read-out, at a larger
magnitude. Agreement stays below R4's 0.80 threshold (0.708–0.758), so the magnitudes remain
readout-specific, but the direction and the zero are not artefacts of the closed candidate
set: generation is more extreme, not less.

## Refuted

- **Lexical overlap as the driver of displacement.** The overlap probe holds candidatehood
  fixed and varies head-noun overlap: `std` (candidate) 0.150 / 0.867 / 0.975 / 1.000 /
  0.508 across the five checkpoints, while `other` (non-candidate, unrelated noun), `shared`
  (non-candidate, the winning candidate's head noun) and `norec` (no destination) are
  **1.000 in all five**. Token counts are matched (`other` 71.5, `shared` 71.9). A location
  that is not in the scored candidate set does not displace the answer even when it shares
  the head noun of the string that wins. The surface-competition hypothesis (H2) is refuted
  in its strong form; the "licensed candidate" reading survives the control it lacked.

- **`C_sep` predicts success (Gate A2).** Fails on all four models. The coefficient sign is
  inconsistent (−2.64, +0.28, −0.30, −1.32) and within bank type `r(C_sep, correct)` is
  +0.018 (consistent) and −0.167 (conflicting). The Qwen log-loss gain is a bank-type
  detector, not a separation effect. This was the methodological centerpiece of the
  protocol and it does not survive.
- **Binary-to-ternary composition (Gate B1).** Fails on all four models, in two distinct
  ways. Qwen and Llama compose *below* every heuristic and below the 0-shot prior: they
  answer with the intermediate term `y` (agreement 0.512 and 0.400) rather than the
  composed target `x` (0.200 and 0.100). Mistral and Phi compose above the surface
  heuristics (Mistral +0.175 over majority, Phi +0.287) but are at parity with copying `y`
  and with the prior (CIs spanning zero). "Models cannot compose" is false for the latter
  two; "models compose above counting and position but not above the intermediate term" is
  what holds.
- **"Mention dominates across tasks."** Withdrawn 2026-11-27; the per-cell analysis shows
  the full-record cell cannot distinguish counting from correctness because the belief
  candidate is both most-mentioned and earliest.
- **"Epistemic access drives arbitration."** Refuted by the lattice data.

## Not established

- **Mechanism.** Three interventions, none passed a selectivity control: mean ablation
  (−26.9 neutral vs −29.4 target), attention knockout (+0.157 control vs +0.097 target),
  path patching (+0.190 own vs −0.081 cross-world, 4 usable rows, SD 1.88 vs 1.85).
  Pre-registered mechanism predictions recorded as untested.
- **Mask supplied by instruction.** Refuted for the four frozen models. The belief- and
  reality-licensing instructions differ by 0.042 in Qwen2.5 (0.117 vs 0.075), by −0.042 in
  Llama (reversed: 0.875 vs 0.917), and not at all in Phi (1.000 vs 1.000); only Mistral
  responds in the intended direction (0.933 vs 0.783). The first probe's Qwen recovery to
  0.542 was wording-specific.
  **But it holds for the post-freeze model.** Qwen3-8B separates by 0.525 (0.533 vs 0.008),
  above the pre-registered 0.30, in the intended direction. Caveats: its neutral
  length-matched control also raises the rate (0.908), so instruction salience is active,
  and its `std` baseline is 0.508 rather than 0.150, so there is less failure to repair.
  The effect is therefore checkpoint-dependent and *ordered by generation within the Qwen
  family*, not a general property of frozen models.
- **Cross-task universality.** Following rates range 0.00 (ICL) to 0.81 (knowledge
  conflict, Mistral), and the ordering does not replicate across tasks: Mistral 0.81 in
  knowledge conflict vs 0.25 on the repetition task, Phi 0.45 vs 0.05 arbitration failure.
- **Scale and language.** All four checkpoints are ≤ 7B and English-only.

## Pending

- **Mainline confirmation.** Experiment B has now been scored on discovery +
  validation for all four frozen models and B1 failed, as recorded above. The
  mainline locked test remains untouched; no exploratory result in this
  document is claim-eligible.
- **Disambiguated mask variant** for Llama, where "the location she could not have
  observed" needs an explicit referent before any claim about instruction-supplied masking.

## The sentence the evidence supports today

> Frozen instruction-tuned models extract every information source correctly and then fail
> to weight the sources by the relation the task licenses. Which locations are mentioned,
> and in what order, moves the answer instead, and the size of that displacement is a
> property of the checkpoint: near-total in Qwen2.5-7B, absent in Phi-3.5-mini, stable
> across three disjoint splits. Demonstrations that are consistent with the target policy
> beat shuffled and irrelevant controls, and for some checkpoints that advantage transfers
> to an unseen representation. The scalar policy-separation measure proposed to explain
> this does not predict it.
