# Source-lattice pilot: discovery verdict and validation predictions

**Date:** 2026-11-26
**Evidence class:** `real_data_exploratory_pilot`, discovery split, 120 worlds.
Not claim-eligible.
**Protocol:** `acl2027_source_lattice_pilot_protocol_20261126.md`
**Files:** `results/acl2027/source_lattice_pilot_20261126/`
- `analysis.json`: the pre-registered Qwen/Llama decision
- `analysis_four_models.json`
- `interactions_post_hoc.json`
- `oracle_analysis.json`

## 1. Pre-registered decision

The pre-registered decision is **go**. Both the spillover and profile-difference criteria hold.

The crossover criterion is defective, so I am not using it as evidence. It was computed on `m = s(QB) - max rival`, and the max operator produces crossovers even when every candidate score is additive. A post hoc per-candidate check shows scores are close to additive. One interaction recurs in Qwen, Llama and Mistral: the move sentence raises the distractor's score when the distractor is not mentioned and lowers it when it is. That is consistent with competition between mentions.

## 2. Lattice results, four models

All effects are main effects with world-cluster 95% CIs.

- **Mention dominates.** Each source sentence raises the score of the location it mentions by +13 to +30 nats. Every other effect is at most 1.7 nats.
- **Spillover in all four models.** The other-agent sentence moves `d = s(QB) - s(RE)` by -1.0 to -1.7. This sentence is irrelevant to the queried agent's belief.
- **The access sentence is weak and its sign varies.** This is the sentence that licenses the belief answer ("{q} did not observe the relocation…"). Its effect on `d`:

  | Model | Effect on `d` |
  |---|---|
  | Qwen | +0.83 |
  | Mistral | +0.45 |
  | Phi | +0.10 |
  | Llama | -0.55 |

  Dropping the sentence changes almost nothing. With only placement and move present, P(s(QB) > s(RE)) is:

  | Model | P(s(QB) > s(RE)) |
  |---|---|
  | Qwen | 0.15 |
  | Llama | 0.87 |
  | Mistral | 0.97 |
  | Phi | 1.00 |

  Mistral and Phi prefer the earlier location whether or not access is stated. Qwen prefers the later location whether or not access is stated.
- **Order effect.** Putting rival sentences first changes `m` by:

  | Model | Change in `m` |
  |---|---|
  | Qwen | +6.3 |
  | Llama | +0.9 |
  | Mistral | about 0 |
  | Phi | -0.35 |

## 3. Extraction versus arbitration on the full record

On the full record I asked one question per source ("Where did {q} place it?", "Where is it now?", the other-agent source, the object source) and compared the answers with the belief question. There are 240 units per model (120 worlds × 2 orders).

| Model | Success | Arbitration failure | Extraction failure |
|---|---|---|---|
| Qwen2.5-7B | 0.15 [0.10, 0.20] | **0.64 [0.57, 0.70]** | 0.21 |
| Llama-3.2-3B | 0.45 [0.38, 0.51] | 0.33 [0.27, 0.40] | 0.22 |
| Mistral-7B | 0.45 [0.39, 0.50] | 0.11 [0.07, 0.15] | 0.45 |
| Phi-3.5-mini | 0.76 [0.70, 0.82] | 0.05 [0.02, 0.07] | 0.20 |

An arbitration failure means the model answered every source question correctly, then chose a different source for the belief question. When it does, the winner is usually reality:

| Model | Reality | Other-agent | Object |
|---|---|---|---|
| Qwen | 119 | 31 | 3 |
| Llama | 58 | 15 | 7 |
| Mistral | 9 | 16 | 1 |
| Phi | 7 | 1 | 3 |

Read together with §2, Qwen's errors are not a reading failure: it knows where the object was placed and where it is now, and answers with the current location. Phi's high success does not show access reasoning either. It prefers the earlier location even when access is never stated (§2).

**Caveats.**
- Extraction questions are worded differently from the belief question.
- "Extraction failure" means at least one of four source questions was wrong. It does not imply the belief answer was wrong.
- Scores are suffix log-probabilities, not generations.

## 4. Predictions for the validation split (written before any validation row is scored)

The validation split has 60 worlds and was not used by any lattice run. The scoring and analysis code is the same. Thresholds are fixed now.

- **P1.** Qwen's arbitration-failure rate is above 0.40, and its CI lower bound is above Llama's point estimate.
- **P2.** Phi's arbitration-failure rate is below 0.15.
- **P3.** Effect of the access sentence on `d`: Qwen minus Llama is positive with a CI excluding 0.
- **P4.** The other-agent sentence's main effect on `d` is negative with a CI excluding 0, in at least 3 of 4 models.
- **P5.** With only placement and move (no access sentence), the per-model rate P(s(QB) > s(RE)) falls within ±0.15 of the discovery values (0.15, 0.87, 0.97, 1.00).

Each prediction is reported as held or failed. None is revised after scoring.

## 5. Locked-test outcome (scored 2026-11-26; 180 worlds, none used before)

All five predictions held.

| Prediction | Discovery | Validation | Locked test | Status |
|---|---|---|---|---|
| P1 Qwen arbitration-failure > 0.40 and above Llama | 0.64 / 0.33 | 0.58 / 0.18 | 0.58 / 0.30 | held |
| P2 Phi arbitration-failure < 0.15 | 0.05 | 0.03 | 0.05 | held |
| P3 access sentence, Qwen minus Llama on `d` | +1.38 | +1.65 | +1.69 | held |
| P4 other-agent sentence negative on `d`, ≥3 of 4 models | 4/4 | 4/4 | 4/4 | held |
| P5 no-access belief-vs-reality preference within ±0.15 | 0.15 / 0.87 / 0.97 / 1.00 | — | 0.16 / 0.84 / 0.99 / 1.00 | held |

Arbitration-failure rates, discovery / validation / locked test:

| Model | Discovery | Validation | Locked test |
|---|---|---|---|
| Qwen2.5-7B | 0.637 | 0.583 | 0.583 |
| Llama-3.2-3B | 0.333 | 0.183 | 0.303 |
| Mistral-7B | 0.108 | 0.175 | 0.081 |
| Phi-3.5-mini | 0.046 | 0.033 | 0.047 |

The P5 check was first computed from the discovery files by mistake; the
numbers above are recomputed from `locked_test/{model}/scores.jsonl`.

Llama's rate moves between splits (0.33, 0.18, 0.30) while the other three are
stable. That is reported as-is; the model-level ordering (Qwen ≫ Llama >
Mistral ≈ Phi) holds in all three splits, and P1 only claims Qwen above 0.40
and above Llama.

## 6. Status of the planned follow-ups

- **Mechanism analysis and cross-task validation are not yet run.** The design
  notes exist (`mechanism_analysis_plan_weeks34_20261126.md`,
  `crosstask_validation_design_weeks56_20261126.md`), but no patching or
  cross-task score has been produced. Any number attributed to those analyses
  elsewhere is a placeholder and must not be cited.
- The cross-task Source Heuristic Score table that appears in the planning
  documents is an illustration of the intended output format, not data.
