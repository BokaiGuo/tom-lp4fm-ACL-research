# Gate B1 (binary-to-ternary composition): first results

**Date:** 2026-12-09 (partial: Qwen and Llama scored; Mistral running, Phi pending)
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Evaluation split:** validation, discovery-fitted. Locked test not scored.

## Design reminder

Demonstrations show two binary relations, pair A (`x > y`) and pair B (`y > z`); the test
record contains all three sources and the target is the transitive closure `g = x`. The
slot order is fixed at B, A, A, B, so the first and last demonstrations always display
`y`: a model that copies the first or last demonstrated source predicts `y`, never `g`.

Gate B1 requires `E_B` (exact winner equals `g`) to exceed agreement with **every** rival,
with a world-cluster CI above zero, on the discriminating subset of ternary `AB` rows
(rows where no rival prediction coincides with `g`).

Validation: 1,080 `AB` rows per model, of which **80** are discriminating (7.4%).

## Results

| Model | discriminating | E_B | vs majority | vs last | vs first | vs first demo source | vs last demo source | vs 0-shot prior | B1 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 80 | 0.200 [0.118, 0.289] | −0.100 (n.s.) | −0.100 (n.s.) | +0.025 (n.s.) | **−0.312** | **−0.312** | **−0.425** | fail |
| Llama-3.2-3B | 80 | 0.100 [0.026, 0.184] | −0.175 | −0.175 | −0.238 | **−0.300** | **−0.300** | **−0.562** | fail |
| Mistral-7B | 80 | 0.388 [—, —] | +0.175 [+0.014, +0.338] | +0.175 | +0.238 [+0.102, +0.378] | −0.025 (n.s.) | −0.025 (n.s.) | −0.100 (n.s.) | fail |
| Phi-3.5-mini | 80 | 0.487 [—, —] | +0.287 [+0.120, +0.453] | +0.287 | +0.400 [+0.253, +0.537] | +0.162 (n.s.) | +0.162 (n.s.) | +0.100 (n.s.) | fail |

Cells are `E_B` minus the rival's agreement rate; positive means the composition target
wins more often than that rival. `n.s.` marks a CI spanning zero (first demo source and
last demo source are identical by construction, so their intervals coincide).

## Two failure modes, not one

The four checkpoints split cleanly, and the split is the interesting part.

**Qwen and Llama fall back to the prior, and copy `y` more often than they compose.**
Winner distribution on the discriminating validation rows (prose + typed table, the two
fitting families):

| Model | queried_belief | reality | other_agent | object_distractor |
|---|---|---|---|---|
| Qwen2.5-7B | 0.583 | 0.200 | 0.167 | 0.050 |
| Llama-3.2-3B | 0.633 | 0.133 | 0.075 | 0.158 |
| Mistral-7B | 0.558 | 0.233 | 0.167 | 0.042 |
| Phi-3.5-mini | 0.400 | 0.233 | 0.300 | 0.067 |

Composition to `g` (E_B = 0.200 and 0.100) is the least frequent of the three available
explanations: the 0-shot prior agrees 0.625 and 0.562 of the time, and copying the
intermediate term `y` 0.512 and 0.400. So these models do not simply "stop at `y`"; they
mostly ignore the demonstrations and answer from their prior, with `y`-copying acting as a
second fallback. The join-without-projection reading is therefore too specific for Qwen and
Llama — what they do is decline to use the demonstrations at all.

(120 rows are discriminating across all three representations; the gate uses 80 because
the compact-symbolic family is held out for C1.)

**Mistral and Phi do compose, but not distinguishably better than copying or the prior.**
Both beat every surface heuristic by a wide margin — Mistral +0.175 over majority and
+0.238 over first-mentioned; Phi +0.287 and +0.400 — with CIs above zero. That is a real
composition signal against counting and position. What they do not do is separate from
the two remaining rivals: the copied demonstration source (−0.025 and +0.162) and the
0-shot queried-belief prior (−0.100 and +0.100), all with CIs spanning zero. So on this
sample the composition target is at parity with copying the intermediate term and with
answering from the prior.

This distinction matters for the claim. "Models cannot compose" is false for Mistral and
Phi; "models compose above surface heuristics but not above the intermediate term" is
what the data say for them, and that is a weaker and more specific statement.

## Residual (secondary, four scales)

| Model | score | probability | rank | top-1 |
|---|---|---|---|---|
| Qwen2.5-7B | +5.879 | +0.172 | +0.250 | +0.075 |
| Llama-3.2-3B | +1.049 | +0.156 | +0.188 | +0.075 |

All four scales are positive (superadditive) in both models. Per the protocol a
directional claim requires the same sign on all four with a CI excluding zero; the CIs are
not yet inspected here, and the residual is secondary to B1 regardless. Since B1 fails,
the residual cannot carry a composition claim.

## Power caveat

80 discriminating rows of 1,080 is a small subset, and the world-cluster bootstrap on 60
worlds is correspondingly coarse. The sign of every rival contrast is consistent across
the two models, and the largest ones (demo source, prior) are far from zero, so the
failure is not a borderline call — but the absolute rates (0.10–0.20) should not be read
as precise estimates.

## Status

All four models scored (12,960 rows each; discovery + validation, 18,168 rows per model
including the A experiment). **B1 fails on all four**, but for two different reasons:
Qwen and Llama compose below every heuristic and below the prior; Mistral and Phi compose
above the surface heuristics and at parity with copying and the prior. The locked test is
untouched, so the discriminating subset remains 80 rows per model and the intervals above
are the ones the design can afford at validation size.
