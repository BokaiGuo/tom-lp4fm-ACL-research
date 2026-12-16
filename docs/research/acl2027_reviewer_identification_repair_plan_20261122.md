# ACL 2027 reviewer-driven identification repair plan

**Date:** 2026-11-22  
**Status:** active pre-confirmatory repair; no new scientific result is claimed  
**Scope:** inference-only evaluation on frozen checkpoints; no pre-training,
continued pre-training, fine-tuning, LoRA, or parameter updates

## 1. Why this repair is required

The current controlled evidence establishes a model-conditional behavioral
measurement gap, but it does not yet identify a scale-independent composition
law. The reviewer identified two rival explanations that must be defeated
before the residual is interpreted structurally:

1. a monotone readout of an additive latent score can create an apparent
   subadditive residual in log-probability margins;
2. a lower-variance shrinkage predictor can win MAE against an additive
   predictor even when no saturation is present.

The repair therefore changes the primary scientific question from:

> Is the residual a subadditive law?

to:

> Does the observed compound pattern remain non-additive after arbitrary
> monotone-link and variance-shrinkage nulls are fitted out of sample?

Until this question is answered, `subadditive composition` remains an
operational residual for a named checkpoint and construction, not a law.

## 2. Revised claim ladder

| Evidence state | Permitted claim | Prohibited claim |
|---|---|---|
| Existing controlled results | model-conditional residual in the measured log-margin scale | scale-free saturation or universal language law |
| Nulls beaten, no crossover | non-additivity not explained by the preregistered monotone-link and shrinkage nulls | unique mechanism or training origin |
| Crossover / double-cancellation survives | scale-independent interaction for the tested task and checkpoint | checkpoint-invariant law |
| Training-stage intervention succeeds | training-stage contribution under the named intervention | general pretraining explanation |
| Mechanistic intervention transfers | bounded causal account for the tested checkpoint/task | human-like source module |

The paper and research ledger must use the weakest row licensed by the data.

## 3. Identification experiments

### 3.1 Monotone-link null (primary gate)

For each model and frozen world, retain the primitive condition scores and
compound score in their native representation. Fit the following models on a
discovery split and evaluate on a world-, template-, and lexicon-disjoint
test split:

1. additive latent predictor with a free monotone link;
2. isotonic additive model with separate condition contributions and a shared
   monotone link;
3. monotone-link model with model-by-construction calibration but no compound
   interaction;
4. unconstrained additive conjoint model with cross-validation-selected
   regularization.

The link is fitted only on discovery data. No monotone transformation may be
chosen after inspecting the locked compound residual. Report held-out log loss,
MAE, rank correlation, calibration, and the residual sign/pattern. Include
double-cancellation checks on balanced pairs of primitive conditions. A
positive residual is not evidence of an intrinsic interaction if the isotonic
additive null reproduces the held-out ordering and magnitude.

### 3.2 Crossover / non-removable-interaction test

Construct a balanced factorial subset in which the competing predictions make
opposite sign predictions for at least one pair of compound cells. The primary
criterion is a preregistered crossover in the ordering of two compounds under
two levels of the second factor. A strictly monotone transformation preserves
ordering and therefore cannot remove a genuine crossover.

If a crossover cannot be constructed without changing the world semantics,
the claim is downgraded to link-relative non-additivity and the absence of a
crossover is reported as a limitation rather than treated as confirmation.

### 3.3 Shrinkage and variance-control nulls

Compare the current additive and saturation predictors against:

- `lambda * additive`, with `lambda` selected on discovery only;
- convex shrinkage toward the world-level grand mean;
- James–Stein-style shrinkage fitted within the discovery split;
- the average of primitive predictions with matched effective degrees of
  freedom;
- a null simulated from additive latent scores passed through the fitted
  monotone link.

Use repeated world-cluster cross-fitting. The primary comparison is held-out
absolute error and signed calibration, not in-sample MAE. Bootstrap confidence
intervals must preserve the world as the sampling unit. A saturation predictor
passes only if it beats the best shrinkage baseline on held-out MAE **and**
signed calibration, with a preregistered minimum effect; variance reduction
alone is not a structural result.

### 3.4 Wording-level random effects

The previous deterministic-string design cannot estimate wording variance.
For each linguistic arm, create at least 10 independently generated,
human-screened realizations per world, with semantic-equivalence checks and
token/length metadata. Cross worlds and realizations in a hierarchical model:

```text
outcome ~ model * construction * topology + (1 | world)
         + (1 | realization) + (1 | world:realization_family)
```

The exact specification may be simplified only if the frozen sample size is
insufficient; in that case report a variance-component sensitivity analysis and
do not generalize a single wording. Discovery, validation, and locked test
realizations must be disjoint.

## 4. External validity and decision consequence

The existing benchmark portfolio remains annotation-first. Reuse released
labels and splits from FANToM, OpenToM, ToMi, ToMBench, Hi-ToM, BigToM,
COMMON-ToM, MuSeToM, and the Percept-ToM extensions. Only provenance and
candidate-insertion fields unavailable in released annotations may receive
new human labels.

Before any natural scoring, freeze an external timestamp containing:

- benchmark versions and checksums;
- eligibility/exclusion rules;
- model revisions and tokenizer hashes;
- exact primary estimands and baselines;
- ranking-change and option-free-prediction thresholds;
- candidate order randomization and response mapping.

The external bridge has two independent tests:

1. **Decision consequence:** pairwise and audited full-set evaluation must be
   compared under a predeclared model-selection policy, including selection
   regret and ranking uncertainty.
2. **Behavioral prediction:** a model fitted on FANToM must predict exact
   omitted-source generation errors on held-out OpenToM (and the reciprocal
   analysis where sample size allows), beyond pairwise margin, answer length,
   option frequency, and format baselines.

Failure of either test is retained as a negative result and removes the
corresponding external-validity claim.

## 5. Training-stage and mechanism work is conditional

No pretraining experiment is authorized in the current project. Insights from
pretraining and latent-taxonomy work may motivate fixed-checkpoint factors,
but cannot be used as evidence about how the current models acquired the
behavior.

Training-stage comparisons (Base → SFT → DPO/RLVR) and activation/path
patching are postponed until the identification gate in Section 3 passes. If
the monotone-link or shrinkage null explains the result, mechanistic
experiments on that residual stop; the appropriate conclusion is a measurement
artifact or scale-relative effect.

## 6. Dependency-ordered execution

| Priority | Task | Pass condition | Stop condition |
|---|---|---|---|
| P0 | Freeze timestamp, splits, model/tokenizer hashes | immutable manifest exists before scoring | no external timestamp → exploratory only |
| P1 | Implement isotonic/additive nulls | cross-fitted test harness and simulation checks pass | implementation cannot recover known additive simulations |
| P2 | Run shrinkage and monotone-link simulations | null recovers its own generating process | calibration or leakage failure |
| P3 | Run fresh crossover/wording pilot | semantic validity and crossed random-effect diagnostics pass | no valid crossover or insufficient wording variance |
| P4 | Score frozen controlled test | scale/shrinkage verdict recorded | nulls explain result → downgrade claim |
| P5 | Natural benchmark bridge | human gates, ranking/prediction thresholds pass | no human validation or no transfer → no natural claim |
| P6 | Conditional mechanism/translation extensions | only after P4/P5 pass | any preceding gate fails |

The four-model GPU discovery runs remain exploratory evidence for interaction
specification. They cannot be used to select a favorable model, construction,
or wording after the fact.

## 7. Immediate repository deliverables

1. `scripts/` implementation of the isotonic additive and shrinkage baselines;
2. a machine-readable simulation report showing recovery under additive latent
   data and monotone links;
3. a preregistration manifest with external timestamp before confirmatory
   scoring;
4. a revision matrix mapping each reviewer objection to a gate, artifact, and
   allowed claim;
5. an explicit negative-result record if any null survives.

No paper-level “law” wording should be restored until the P4 verdict is
positive under the locked protocol.
