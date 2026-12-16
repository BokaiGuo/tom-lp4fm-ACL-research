# Missing-evidence closure: provenance, selection, and evaluation consequence

Date: 2026-10-08
Status: research-only update; manuscript and submission package unchanged.

## Why this work was added

The existing paper established a nested measurement gap: a model can rank the
queried belief above reality while ranking another candidate above both.  A
strict reviewer can still ask three sharper questions:

1. Is active source provenance stronger than a matched inactive candidate, or
   is the result merely generic multi-candidate capture?
2. Does conditioning on a correct belief answer distort the apparent FANToM
   target error?
3. Does typed evaluation change an actual comparison between models?

This update answers those questions using frozen score files before requesting
new GPU experiments.

## 1. Active other-agent provenance is not a portable amplification law

Stage 69 contains matched `role_decoy`, `object_decoy`, and
`role_object_decoy` cells for every world, linguistic arm, length, and lexical
rotation.  The candidate strings and token-role assignments are identical
across the cells.  In the `role_decoy` cell the other-agent candidate is an
actual other character's belief; in the `object_decoy` control the same
candidate is an inactive mentioned location.

| Model | Conditional agent excess capture | Paired agent-margin gain | Reviewer gate |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | +1.23 pp [-0.78, 3.24] | -2.569 [-3.017, -2.124] | fail |
| Llama-3.2-3B-Instruct | +57.07 pp [52.55, 61.97] | +6.269 [5.948, 6.593] | pass |

The cross-model gate fails.  The Qwen joint-incidence difference is positive
(+3.80 pp [2.50, 5.16]), but it disappears after conditioning on binary
correctness, and its candidate-minus-belief margin moves in the opposite
direction.  Llama shows a large, internally coherent provenance effect.

Decision: `stage69_agent_provenance_amplification_not_portable`.

Allowed conclusion: the general pairwise-versus-multi-candidate gap is robust,
but amplification from active other-agent provenance is checkpoint-conditional.

Forbidden conclusion: a shared typed-source selection law or internal source
representation.

Evidence:

- Protocol: `docs/research/coling2027_stage69_provenance_discriminator_protocol_20261008.md`
- Machine verdict: `results/coling2027/stage69_provenance_discriminator_20261008/provenance_discriminator_decision.json`
- Matched audit rows: `results/coling2027/stage69_provenance_discriminator_20261008/matched_pressure_audit.csv`
- Internal figure: `results/coling2027/missing_evidence_closure_20261008/Figure_1_provenance_discriminator.{pdf,svg,png}`

### Prospective generic-distractor discriminator

The retrospective comparison above was followed by a new, frozen 120-world
experiment designed specifically around the reviewer's strongest alternative
explanation.  Each world crosses other-agent, irrelevant-object, and generic-
mention provenance while preserving the same four candidate strings, two-token
length, two mentions per candidate, focal-candidate distance, four lexical and
answer-position rotations, and two surface realizations.  The 2,880 rows per
model contain no world-state overlap with the earlier pool.

| Model | Other-agent focal capture | Generic focal capture | Other-agent - generic | Frozen gate |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct (8-bit) | 6.46% [4.69, 8.33] | 0.83% [0.31, 1.46] | +5.63 pp [3.85, 7.50] | fail |
| Llama-3.2-3B-Instruct (float16) | 15.94% [13.12, 18.85] | 35.73% [31.88, 39.69] | -19.79 pp [-23.96, -15.73] | fail |

Qwen is directionally positive in both surfaces, all three template families,
all four candidate sets, and every leave-one-world-out fit, but its primary
interval does not clear the preregistered five-point lower-bound threshold.
Llama reverses the primary contrast; both surfaces, all template families, all
candidate sets, and every leave-one-world-out fit are negative.  The result is
therefore not merely underpowered portability evidence: the named checkpoints
exhibit opposite provenance behavior under the matched prospective control.

Decision: `general_pairwise_top1_blind_spot_only`.  The portable typed-source
claim is rejected, and the frozen failure action prohibits adding checkpoints
to rescue it.

Evidence:

- Protocol: `docs/research/coling2027_generic_distractor_protocol.md`
- Cross-model verdict: `runs/coling2027_generic_distractor_20261008/cross_model_verdict.json`
- Reader-facing research verdict: `docs/research/coling2027_generic_distractor_verdict_20261008.md`
- Model analyses and full score tables: `runs/coling2027_generic_distractor_20261008/`

## 2. Conditional FANToM error is not the full prevalence estimate

For Qwen2.5-7B-Instruct in the inaccessible pool, the new joint contingency
analysis gives:

| Target family | Unconditional target error | Joint belief-correct and target-wrong | Target error given belief correct |
|---|---:|---:|---:|
| Fact | 21.73% [19.38, 24.11] | 5.22% [3.93, 6.60] | 17.27% [13.39, 21.23] |
| Access | 51.79% [48.68, 55.06] | 10.83% [9.16, 12.57] | 35.82% [30.95, 40.84] |
| Answerability | 25.08% [22.72, 27.38] | 4.36% [3.27, 5.56] | 14.43% [10.93, 18.18] |

Belief accuracy in this pool is 30.22%.  The conditional statistic is useful,
but it cannot be read as the population prevalence of target error or as a
causal decomposition into serial reasoning stages.  Future reporting must show
all three columns together.

The completed Llama-3.2-3B-Instruct float16 run shows the same distinction
between unconditional, joint, and conditional quantities:

| Target family | Unconditional target error | Joint belief-correct and target-wrong | Target error given belief correct |
|---|---:|---:|---:|
| Fact | 27.57% [25.19, 29.94] | 3.19% [2.22, 4.23] | 11.48% [8.22, 14.88] |
| Access | 76.25% [73.82, 78.66] | 13.32% [11.48, 15.16] | 47.90% [41.96, 53.92] |
| Answerability | 61.06% [58.95, 63.19] | 9.42% [7.89, 11.03] | 33.89% [28.68, 39.38] |

Truth-polarity contrasts also expose a crossover hidden by the overall access
difference:

- true claims: access - fact = +66.90 pp [58.08, 75.19];
- false claims: access - fact = -9.35 pp [-16.10, -2.61].

Thus Qwen does not support a polarity-invariant access-demand law.

Llama does pass the frozen generic-verification gate on its own: access-minus-
fact is +36.41 pp [30.53, 42.62] and answerability-minus-fact is +22.41 pp
[17.03, 28.05]. Qwen fails the same gate because answerability-minus-fact is
-2.84 pp [-8.38, 3.05]. Both checkpoints reject epistemic-family equivalence:
access-minus-answerability is +21.39 pp [16.46, 26.45] for Qwen and +14.01 pp
[10.08, 18.04] for Llama, outside the frozen plus-or-minus-five-point band.

Decision: `aggregate_access_difference_not_polarity_robust`. The two-model
generic-verification rival is not weakened under the frozen conjunction, and
no unified epistemic-family claim is licensed.

Evidence:

- JSON: `runs/coling2027_fantom_semantic_demand_20261008/qwen25_7b_instruct_full_8bit_joint_contingency.json`
- Cells: `runs/coling2027_fantom_semantic_demand_20261008/qwen25_7b_instruct_full_8bit_joint_contingency.csv`
- Llama JSON: `runs/coling2027_fantom_semantic_demand_20261008/llama32_3b_instruct_full_fp16_joint_contingency.json`
- Llama cells: `runs/coling2027_fantom_semantic_demand_20261008/llama32_3b_instruct_full_fp16_joint_contingency.csv`
- Cross-model verdict: `runs/coling2027_fantom_semantic_demand_20261008/cross_model_semantic_demand_verdict.json`

## 3. Typed evaluation separates models that binary accuracy does not order

On the identical 11,520-row exact-balanced manifest:

| Metric | Qwen2.5-7B-Instruct | Llama-3.2-3B-Instruct | Qwen - Llama |
|---|---:|---:|---:|
| Binary accuracy | 66.12% | 67.42% | -1.30 pp [-4.84, 2.26] |
| Typed accuracy | 57.20% | 40.54% | +16.66 pp [12.98, 20.40] |

The point estimates reverse, but the paired world-bootstrap probability of the
joint reversal is 76.62%, below the prespecified retrospective 90% threshold.
Therefore a robust ranking-reversal claim is not licensed.  The supported
secondary consequence is narrower and still material: binary accuracy does not
reliably order these two profiles, whereas typed accuracy separates them by a
large positive interval.

Decision: `binary_near_tie_typed_named_checkpoint_separation`.

Evidence:

- Protocol: `docs/research/coling2027_binary_typed_ranking_protocol_20261008.md`
- Machine verdict: `results/coling2027/binary_typed_model_ranking_20261008/binary_typed_ranking_decision.json`
- World-level table: `results/coling2027/binary_typed_model_ranking_20261008/world_level_binary_typed_ranking.csv`
- Internal figure: `results/coling2027/missing_evidence_closure_20261008/Figure_2_binary_typed_separation.{pdf,svg,png}`

## 4. The output-level bridge is checkpoint-conditional

The 720-row complete-sequence profiles were connected to strict, constrained
greedy generation for both named checkpoints. Both outputs map uniquely on all
rows.

| Model | Wrong generated source given binary sequence correctness | High-margin subset | Gate |
|---|---:|---:|---|
| Qwen2.5-7B-Instruct | 16.17% [11.32, 20.59] | 14.81% [9.98, 19.24] | pass |
| Llama-3.2-3B-Instruct | 8.85% [3.89, 15.01] | 7.59% [3.26, 13.24] | fail |

Llama supplies 43 such outputs (31 reality, 12 other-agent), so the phenomenon
is not absent in the observed sample. Its world-bootstrap lower bounds do not
clear the frozen 5% gate, however. The two-model replication claim therefore
fails and the result remains Qwen-supported, Llama-unresolved at this sample
size. This is an output-interface result, not a naturalistic dialogue or
internal-routing result.

Decision: `typed_output_hidden_capture_partial_or_model_conditional`.

Evidence:

- Protocol: `docs/research/coling2027_cross_model_generation_bridge_protocol_20261008.md`
- Machine verdict: `results/coling2027/typed_generation_bridge_20261008/cross_model_decision.json`
- Llama generations: `runs/coling2027_typed_generation_bridge_20261008/llama32_3b_greedy_generations.csv`
- Internal figure: `results/coling2027/missing_evidence_closure_20261008/Figure_3_generation_bridge.{pdf,svg,png}`

## 5. Research-side reproducibility gap is closed

The reproducibility lock records exact Python package versions, Python/OS/libc/
CUDA/driver/GPU metadata, and full SHA-256 identities for the official FANToM
data, local model shards and tokenizer files, final score tables, verdicts, and
run ledger. Model names or configuration hashes are not used as substitutes for
the weight bytes.

Evidence:

- Protocol: `docs/research/coling2027_reproducibility_lock_protocol_20261008.md`
- Machine lock: `results/coling2027/reproducibility_lock_20261008/research_environment_lock.json`
- Package pins: `results/coling2027/reproducibility_lock_20261008/requirements-research-lock.txt`
- Commands: `results/coling2027/reproducibility_lock_20261008/run_commands.md`

## Updated claim ledger

| Candidate claim | Status | Allowed wording |
|---|---|---|
| Pairwise false-belief accuracy can hide a different top candidate | supported | Retain for the tested profiles and manifests. |
| Active other-agent provenance universally amplifies capture | rejected | Amplification is large for Llama but not portable to Qwen. |
| Matched other-agent provenance has portable excess capture over a generic plausible distractor | rejected prospectively | Qwen is weakly positive but misses the frozen interval gate; Llama reverses the effect. |
| FANToM access verification is uniformly harder than fact verification | rejected as a portable law | Qwen reverses across true/false claims; Llama passes individually, so the two-model conjunction fails. |
| Typed evaluation changes model comparison | supported, narrow | It separates two named profiles that binary accuracy cannot reliably order. |
| Binary and typed metrics robustly reverse model rankings | not supported | Point reversal exists, but joint bootstrap probability is only 76.62%. |
| Output-level hidden capture replicates across both named profiles | not supported at the frozen gate | Qwen passes; Llama has a positive point estimate but a lower interval below 5%. |
| The completed research environment is byte-identifiable | supported | Exact software/hardware metadata and declared input hashes are frozen. |

## Completed computational gates and remaining human boundary

The Llama scorer completed all 10,440 logical rows. Both model files contain
870 sets, 10,440 unique score IDs, and 5,220 family/truth groups with exactly
two answer rotations per group. The semantic analysis, joint contingency
analysis, and cross-model verdict are complete.
The result is a model- and polarity-dependent boundary, not a portable
access-demand law. The two-model generation bridge is also complete and its
failed portability gate is retained above.

Human validation of construction purity remains unperformed. It cannot be
closed by another model run and no human judgments are fabricated here. The
claim therefore remains about controlled construction packages rather than
isolated psycholinguistic primitives or human linguistic universals.

All presently authorized computational reviewer gaps are closed. The outcome
is deliberately mixed: the evaluation consequence survives, while portable
source amplification, polarity-invariant access demand, robust rank reversal,
and two-model output-bridge replication do not.  The prospective generic-
distractor experiment strengthens this from an unresolved alternative
explanation to a direct cross-model sign reversal under matched controls.
