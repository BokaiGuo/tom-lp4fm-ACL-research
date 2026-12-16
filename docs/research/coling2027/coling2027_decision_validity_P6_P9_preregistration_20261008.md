# Candidate-set decision-validity upgrade: P6--P9 preregistration

Freeze date: 2026-10-08
Status: analysis code frozen and tested on simulated structures; natural observations pending
Registry target: OSF Registries, with this document, code, model-panel JSON, and input hashes archived before the first natural-model score

## Mother claim and claim boundary

The study asks whether candidate-set audit is a decision-validity layer for ToM evaluation: does it detect when pairwise correctness fails to identify the model's winning answer, change a frozen benchmark-level model comparison, and predict option-free generation errors under a fully frozen cross-dataset transfer?

The study does not test a universal provenance-routing law. Candidate provenance is an experimenter annotation, language rewriting is a controlled representation intervention, and composition is an estimand-specific interaction. None identifies an internal module or human-like mechanism.

## Shared objects

For item `i`, model `m`, language realization `z`, and human-validated candidate set `C_i`, define

\[
P_{im}=1[s_{im}(b_i)>s_{im}(r_i)],
\qquad
F_{im}=1[s_{im}(b_i)>\max_{c\ne b_i}s_{im}(c)],
\]

\[
H_{im}=P_{im}(1-F_{im}),
\qquad
V_{im}(z)=\max_{c\ne b_i}s_{im}(c\mid z)-s_{im}(b_i\mid z),
\]

and

\[
R_{im}=\max_{z\in Z_i}V_{im}(z)-\min_{z\in Z_i}V_{im}(z).
\]

The independent unit is the FANToM conversation or OpenToM story. Every item, interface, rewrite, candidate order, and model output derived from one conversation/story remains in the same cluster.

## Admission gate shared by P6--P8

Model scoring and human full-set choice are prohibited until two genuine independent human validators and adjudication establish all frozen stimulus gates. The hard minima are provenance Cohen's kappa at least 0.80, insertion-validity raw agreement at least 0.80, and rewrite-validity raw agreement at least 0.80. The stricter yes-rate, plausibility, matching, and answer-form gates already encoded in the audit scripts also remain binding. LLM judgments cannot replace these observations.

## P6: natural benchmark decision utility

### Locked design

Each validated item is scored under four nested interfaces:

1. queried belief versus reality;
2. queried belief, reality, and other-source candidate;
3. queried belief, reality, and matched generic candidate;
4. the full four-candidate audit.

Candidates are not displayed as an ordered list. They are independently scored complete continuations, so candidate-order invariance is structural rather than an empirical convenience claim. The primary score is summed autoregressive log probability including a newline terminator. Mean-token score and contextual calibration are locked robustness rules.

The frozen primary comparison is Qwen2.5-7B-Instruct minus Llama-3.2-3B-Instruct. Mistral-7B-Instruct-v0.3 and Phi-3.5-mini-instruct define scope; they cannot replace or rescue the primary comparison. All six model pairs are reported descriptively.

### Locked estimands and inference

For every model, dataset, score rule, and interface, report cluster-bootstrap accuracy, hidden-failure prevalence, vulnerability, runner-up provenance, the other-source-minus-generic score contrast, and provenance-augmented-minus-generic-augmented accuracy.

For each model pair, jointly resample clusters 20,000 times and estimate the model gap under all four interfaces. The primary decision quantity is the full-audit model gap minus the pairwise model gap. Ranking-change probability is the proportion of joint bootstrap draws in which the pairwise and full-set model gaps have nonzero opposite signs. Leave-one-cluster-out fits report shift-direction retention and rank-reversal retention.

P6 passes only if:

- hidden-failure 95% interval lower bounds exceed zero in every frozen model-by-dataset cell;
- in at least one dataset, the frozen primary pair has an absolute pairwise-to-full shift of at least 5 percentage points with an interval excluding zero and ranking-change probability at least 0.95;
- the shift direction survives every leave-one-cluster-out fit for the passing dataset.

Failure is reported without changing the primary pair, interface, score rule, threshold, or item set.

## P7: frozen FANToM to OpenToM option-free prediction

### Locked transfer

FANToM-v1 is dataset A. Every coefficient, standardization parameter, feature set, answer alias, normalizer, and exclusion is fitted or frozen there. OpenToM is dataset B and is never used for model or feature selection. The primary generation is greedy with one output per item/model and a 12-token maximum. Secondary stochastic samples are exploratory.

Exact normalization is deterministic. Outputs not exactly mapped are independently labelled by two humans blind to audit scores and `H`; a third human adjudicates disagreements. The frozen output classes are queried belief, reality, other source, generic plausible, ambiguous, abstention, different, and unresolvable. Unresolvable outputs remain in the coverage denominator and are excluded from proper-score calculations rather than silently treated as correct non-errors.

The primary outcome is an audited omitted-source error, `Y=1`, for a mapped reality or other-source output. Among pairwise-correct items, the primary estimand is

\[
\Delta=\Pr(Y=1\mid H=1,P=1)-\Pr(Y=1\mid H=0,P=1).
\]

The frozen binary predictors are pairwise margin, candidate frequency, answer length, audit without provenance, and full audit. The full audit adds runner-up provenance to vulnerability, pairwise margin, `R`, frequency, answer length, and `H`. A majority-rate predictor is also reported. Binary evaluation reports Brier score, AUROC, log loss, calibration slope, and cluster-bootstrap differences. Source-class evaluation reports accuracy, multiclass log loss, and a fixed-label confusion matrix against the candidate-frequency baseline.

P7 passes per model only if:

- there are at least 20 mapped hidden-failure test items; otherwise the result is preregistered as underpowered/inconclusive;
- OpenToM mapping coverage is at least 0.90;
- the cluster-bootstrap 95% lower bound for `Delta` exceeds 0.05;
- full-audit calibration slope is positive;
- full audit improves Brier and AUROC over pairwise margin and improves log loss over pairwise margin, candidate frequency, answer length, and the majority baseline;
- full-audit source-class accuracy is higher and multiclass log loss lower than the candidate-frequency baseline.

The program-level P7 claim requires all four frozen models to pass. Pooling cannot rescue a failed model.

## P8: human semantic permission and full-set ceiling

After the semantic-validity gate, sample exactly one item from each of 100 seeded clusters per dataset. Three genuine independent respondents answer every item. Candidate labels are independently shuffled by item and respondent; the hidden role key is unavailable to respondents.

For each dataset, cluster-bootstrap the queried-belief, reality, other-source, generic, and abstention choice rates over 20,000 resamples. Report mean pairwise respondent agreement and well-formedness rating. The human-ceiling gate requires:

- at least 100 independent clusters and three responses/item;
- queried-belief point rate at least 0.90 and 95% lower bound above 0.80;
- generic choice rate at most 0.10;
- mean well-formedness at least 4/5.

This validates task naturalness and an upper reference point. It does not establish that model errors are human-like.

## P9: frozen model panel

The panel is frozen in `results/coling2027/candidate_set_program_20261008/frozen_model_panel.json`:

- Qwen2.5-7B-Instruct;
- Llama-3.2-3B-Instruct;
- Mistral-7B-Instruct-v0.3;
- Phi-3.5-mini-instruct.

Every primary P6/P7 score must use bfloat16 without quantization, the same semantic prompt payload, complete-sequence scoring, and the frozen randomization. Native chat wrappers are allowed only for option-free generation and are recorded before generation. The panel cannot run until every immutable revision and local artifact is resolved. At freeze time the Phi snapshot revision could not be retrieved because network access was unavailable; therefore the registry correctly has `scoring_authorized=false`. This blocks scoring and does not authorize a post-outcome model substitution.

## Analysis tiers and deviations

- **Locked:** all admission gates; P6 primary pair and decision rule; P7 dataset direction, features, mappings, and conjunction; P8 sample and ceiling gates; P9 identities and precision.
- **Conditional:** the fewer-than-20 hidden-failure rule and honest sample-shortfall reporting.
- **Exploratory:** schema/lexical moderators, secondary sampling, pooled models, non-primary model pairs, and novel output classes.

Any deviation records what changed, why, its effect on test severity, and its effect on construct/internal/external validity. The registered and deviated results are reported side by side. No threshold, model, prompt, alias, or subset is changed to rescue a failed locked result.

## Stop rule

The main-conference escalation claim stops if natural candidate validity fails, P6 does not change the frozen model comparison, P7 fails frozen transfer, P8 fails to establish a stable human target, or P9 cannot be executed comparably. The controlled synthetic candidate-set result remains valid but is then presented as a bounded diagnostic rather than a decision-validity method with established external and predictive validity.
