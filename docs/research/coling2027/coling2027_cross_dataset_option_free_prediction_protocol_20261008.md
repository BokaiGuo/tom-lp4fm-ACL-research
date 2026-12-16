# Cross-dataset option-free prediction preregistration

Freeze date: 2026-10-08, before any option-free generations for this study
Status: dataset roles and analysis rules frozen; candidate construction and
human validation remain pending
Primary unit: FANToM conversation / OpenToM story

## Question

Does a candidate-set audit identify pairwise-correct items that later produce
an omitted-source error under option-free generation, and does that relation
transfer from FANToM to a locked OpenToM-derived test set?

For item $i$, let $P_i$ denote queried-belief-over-reality pairwise
correctness and $F_i$ denote queried-belief top-1 correctness over the full,
human-validated four-candidate set. The audit flag is

\[
H_i=P_i(1-F_i).
\]

The primary generation outcome is $Y_i=1$ when a mapped option-free answer is
not the queried belief and maps to reality or the explicitly licensed
other-source candidate. Generic-distractor selections are reported separately
and are not silently relabelled as source errors.

## Locked dataset roles

- **Dataset A, FANToM-v1:** fit/calibration data. Predictor coefficients,
  decision thresholds, answer aliases, and all exclusion logic are frozen here.
- **Dataset B, OpenToM:** external test. No coefficient, threshold, prompt,
  normalization, alias, or exclusion may be selected after inspecting its
  generations.

All variants of a conversation/story remain in one cluster. Only items that
pass the preregistered constructor, two-annotator validity gates, and blind
adjudication enter either dataset. This quality filter is applied identically
without inspecting model scores or generations. A shortfall is reported as
such; it is not repaired by relaxing validity gates.

The machine-readable pre-generation registry is
`runs/coling2027_option_free_prediction_20261008/cluster_registry.csv`.

## Frozen generation interface

Each named model receives the validated context and original question without
answer options, followed by one fixed answer-only instruction. Decoding is
greedy with one generation per item/model. Chat templates, maximum output
length, stop strings, model revisions, and prompt bytes are written to the
execution manifest before the first generation. Any runtime failure is retried
with identical bytes and configuration; no answer-contingent retry is allowed.

## Answer normalization and mapping

Before generation, each adjudicated candidate receives a frozen alias list.
The deterministic normalizer applies Unicode NFKC, case folding, whitespace
collapse, removal of surrounding quotation/backtick characters, and removal of
one terminal punctuation mark. It does not stem, fuzzy-match, drop articles, or
use an embedding model.

Mapping proceeds in this order:

1. unique normalized exact match to a candidate or its frozen aliases;
2. otherwise, blinded dual-human mapping to queried belief, reality,
   other-source, generic, ambiguous, abstention, genuinely different answer,
   or unresolvable;
3. disagreements are adjudicated without access to $H_i$, full-set scores, or
   the desired prediction.

Disagreements require a third blinded human adjudicator. Coverage is the
proportion assigned a non-unresolvable role. The primary gate
requires at least 90% coverage separately for every preregistered model on the
locked OpenToM set. Unresolved outputs remain in the denominator and are not
selectively excluded.

## Locked estimand and decision rule

The primary estimand is computed among pairwise-correct locked-test items:

\[
\Delta=\Pr(Y=1\mid H=1,P=1)-\Pr(Y=1\mid H=0,P=1).
\]

Uncertainty uses a 20,000-resample percentile bootstrap over independent
OpenToM story IDs. The confirmatory transfer gate passes only if, for every
preregistered model:

1. mapping coverage is at least 90%;
2. the 95% interval lower bound for Δ exceeds 0.05;
3. a logistic calibration slope for the continuous full-set vulnerability
   score is positive on OpenToM; and
4. the Dataset-A-fitted audit predictor outperforms each separately fitted
   baseline on OpenToM log loss: pairwise margin, answer length, candidate
   context-frequency, and the Dataset-A majority rate. Brier and AUROC are
   compared directly with pairwise margin. Proper-score evaluation uses mapped
   outputs only; unresolvable outputs remain in the coverage denominator and
   are never silently coded as non-errors.

Baseline ties or unresolved intervals fail the conjunction; they are not
described as positive evidence. Per-model estimates and the pooled estimate are
reported, with model as a fixed stratification factor and story as the
resampling unit. The per-model conjunction is primary; pooling cannot rescue a
failed model. The source-class test additionally requires full-audit accuracy
and multiclass log loss to improve over the candidate-frequency baseline, with
a fixed-label confusion matrix reported. All four models in the frozen P9 panel
must pass.

## Analysis tiers

- **Locked:** coverage, Δ, its story-bootstrap interval, calibration slope,
  held-out log-loss comparisons, and the four-part conjunction above.
- **Conditional:** if fewer than 20 mapped $H=1$ OpenToM stories exist for a
  model, report estimates and intervals but classify the prediction gate as
  underpowered/inconclusive rather than pool models or lower the threshold.
- **Exploratory:** error-type breakdowns, schema/lexical moderators, and novel
  answer categories. These cannot promote the primary claim.

No multiplicity correction is needed for the conjunctive success rule: every
model and every component must pass. Any additional inferential comparisons
form one exploratory family and use Holm correction.

## Stopping and deviation policy

Failure of cross-dataset transfer stops the main-conference escalation claim;
it does not erase a within-benchmark candidate-set diagnostic. No new model,
prompt, alias, or threshold may be added to rescue the locked result.

Every deviation records: what changed, why it changed, whether it made the test
more or less severe, and its effect on construct/internal/external validity.
The preregistered and deviated analyses are reported side by side. Manuscript
editing remains blocked until the natural-benchmark and prediction gates have
resolved.
