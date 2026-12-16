# Mainline Gate A and the explicit-mask probe: four-model results

**Date:** 2026-12-09
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Scoring contract:** `joint_prompt_space_candidate_suffix_v2`, raw prompt, microbatch 1.
**Evaluation split:** validation (discovery used for fitting). Locked test never scored.

Two result sets are reported here: the first execution of Experiment A's gates on the
four-model panel, and the explicit-mask probe pre-registered in
`acl2027_mask_probe_prereg_20261209.md`.

---

## 1. Experiment A: A1 passes on three of four, A2 fails on all four

Scores: `results/acl2027/mainline_exploratory_a/{model}/scores.jsonl` (8,562 rows per
model; discovery + validation). Gates: same directories, `gates.json`.

### 1.1 Gate A1 (consistent beats relation-shuffled and irrelevant)

| Model | consistent − shuffled | 95% CI | consistent − irrelevant | 95% CI | A1 |
|---|---|---|---|---|---|
| Qwen2.5-7B | +0.252 | [+0.197, +0.309] | +0.558 | [+0.473, +0.645] | **pass** |
| Llama-3.2-3B | +0.147 | — | +0.103 | — | **pass** |
| Mistral-7B | +0.457 | — | +0.177 | — | **pass** |
| Phi-3.5-mini | +0.475 | [+0.418, +0.533] | −0.047 | [−0.091, −0.009] | **fail** |

Phi fails in an informative direction: its consistent banks are *worse* than the
token-matched irrelevant banks, with a CI entirely below zero. Its discovery accuracy is
the highest of the four on consistent banks (0.931) and also the highest on conflicting
banks (0.678), so its 0-shot prior is already largely correct and the demonstrations add
little — but the irrelevant control still beats them, which is not a ceiling effect.

Discovery accuracy by bank type:

| Model | consistent | conflicting |
|---|---|---|
| Qwen2.5-7B | 0.883 | 0.362 |
| Llama-3.2-3B | 0.675 | 0.200 |
| Mistral-7B | 0.853 | 0.624 |
| Phi-3.5-mini | 0.931 | 0.678 |

### 1.2 Gate A2 (`C_sep` predicts exact-winner success): fails on all four

| Model | mean log-loss M0 − M1 | 95% CI | discovery `C_sep` coefficient | A2 |
|---|---|---|---|---|
| Qwen2.5-7B | +0.0152 | [+0.0038, +0.0260] | **−2.639** | fail |
| Llama-3.2-3B | −0.0002 | — | **+0.284** | fail |
| Mistral-7B | +0.0009 | — | **−0.303** | fail |
| Phi-3.5-mini | +0.0047 | [+0.0007, +0.0087] | **−1.319** | fail |

Both conditions are required (`CI above zero` **and** `coefficient > 0`). No model
satisfies both, and the coefficient sign is not consistent: −2.64, +0.28, −0.30, −1.32.

The Qwen case was diagnosed in detail. `C_sep` is systematically higher in conflicting
banks (0.911 vs 0.832) where accuracy is much lower (0.362 vs 0.883), so a pooled
negative coefficient is a bank-type detector. Within bank type the relation vanishes:

| Bank | r(`C_sep`, correct) |
|---|---|
| consistent | +0.018 |
| conflicting | −0.167 |

**Reading.** Policy-separation coverage, as a scalar, does not predict exact-winner
success on any of the four checkpoints, and its apparent effect changes sign across them.
This is a refutation of the `C_sep` hypothesis as specified, not a power problem: the
three models with near-zero log-loss gain (Llama, Mistral, Phi) and the one with a
genuine gain (Qwen) disagree about the sign of the predictor.

### 1.3 Gate C1 (transfer to compact symbolic)

| Model | verdict |
|---|---|
| Qwen2.5-7B | transfers (held-out +0.296 and +0.624, both CI above 0) |
| Mistral-7B | transfers |
| Llama-3.2-3B | does not transfer |
| Phi-3.5-mini | not evaluated (A1 failed on the fitting families) |

---

## 2. Explicit-mask probe

720 rows per model (120 worlds × 3 task lines × 2 cells). `std × PM` reproduced the
lattice P+M cell byte for byte in 120 of 120 worlds for all four models, so the baseline
is the same measurement as the per-cell result.

Queried-belief winner rate:

| Model | std×PM | mask×PM | mask_len×PM | std×FULL | mask×FULL | mask_len×FULL |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 0.150 | **0.542** | 0.175 | 0.133 | **0.325** | 0.117 |
| Llama-3.2-3B | 0.867 | **0.525** | 0.992 | 0.475 | 0.533 | 0.792 |
| Mistral-7B | 0.975 | 0.983 | 1.000 | 0.842 | 0.925 | 0.975 |
| Phi-3.5-mini | 1.000 | **0.917** | 1.000 | 0.875 | 0.700 | 0.992 |

Winner distributions are two-way (queried_belief vs reality) in every cell; no other
candidate wins.

### 2.1 Pre-registered predictions

| Prediction | Result |
|---|---|
| P-K1 `std×PM` reproduces the lattice baseline | **held** exactly (0.150 / 0.867 / 0.975 / 1.000) |
| P-K2 Qwen `mask×PM` ≥ 0.70 | **failed** (0.542) |
| P-K3 Qwen `mask_len×PM` ≤ 0.40 and margin ≥ 0.30 | **held** (0.175; margin 0.367) |
| P-K4 Mistral and Phi ≥ 0.90; Llama ≥ its `std` value | **partly failed** (Mistral 0.983 and Phi 0.917 hold; Llama 0.525 < 0.867) |
| P-K5 Qwen `mask×FULL` ≥ 0.30 | **held** (0.325) |

### 2.2 Reading

The pre-registered decision table had three bins. The Qwen result falls between two of
them, so the probe is **inconclusive by its own rule**: 0.542 is a large recovery
(+0.392 over `std`) that the length-matched control does not produce (0.175, margin
0.367), but it is not the ≥ 0.70 that would license "the mask is computable and merely
not applied".

What the probe does establish:

1. **The effect is content-specific in all four models.** `mask` and `mask_len` differ by
   0.367 (Qwen), −0.467 (Llama), −0.017 (Mistral), −0.083 (Phi). Prompt length and a
   generic "attend carefully" instruction are not the cause; the licensing content is.
2. **Its direction is heterogeneous.** The same sentence raises Qwen by 0.39, is inert
   for Mistral, and *lowers* Llama by 0.34 and Phi by 0.08.
3. **Llama's decline is a misparse, not a mask failure.** Under `mask` its winner
   distribution moves from 0.867/0.133 to 0.525/0.475 toward **reality** — the opposite
   of what the instruction asks. So for Llama the instruction is read with the wrong
   referent (the queried agent is taken to have observed, or "the location she could not
   have observed" is bound to the placement location). This probe cannot distinguish
   "no mask" from "mask applied to the wrong slot", and for Llama it is the latter.

**Consequence for the tensor-logic framing.** The "missing step function, suppliable by
instruction" account is partially supported for Qwen only, and the manipulation is not
clean enough on the other three to test it. The stronger claim — that the failure is a
single missing inference step — is not supported by this probe.

---

## 3. What this changes

- `C_sep` as the paper's methodological centerpiece is **refuted**. The surviving result
  is descriptive: consistent demonstrations beat relation-shuffled and irrelevant ones
  (A1, three of four models), and that contrast transfers to a held-out representation
  for two of them (C1).
- The mask probe shows the licence relation is partly addressable by instruction but in
  a checkpoint-specific direction, which is consistent with the arbitration result being
  a property of the checkpoint rather than a shared missing step.
- Experiment B (B1, binary-to-ternary composition; the contraction over the intermediate
  source) is the remaining untested mainline gate and is independent of `C_sep`. Scoring
  is running on discovery + validation for all four models.

## 4. Open

- A1's control pairing uses `queried_belief` as the reference role for shuffled and
  irrelevant rows; this is a convention of the analyzer, not of the protocol, and is
  carried into every A1 number above.
- Llama's mask anomaly needs a variant with an unambiguous referent ("the location in the
  first sentence is the one she did observe; the one in the second she did not") before
  any claim about instruction-supplied masking is made.
- All models remain ≤ 7B and English-only; the proposed larger/never-generation models
  are blocked (no network to HuggingFace, 26 GB free disk).
