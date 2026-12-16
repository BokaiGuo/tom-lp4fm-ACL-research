# Unified candidate-set terminology and claim levels

Date: 2026-10-08
Status: canonical research framing; manuscript insertion deferred until P1/P2
resolve

## Controlling hierarchy

```text
Candidate-set identifiability
  What decision does the evaluation identify over the licensed candidate set?
        ↓
Typed source arbitration
  Which experimenter-typed candidate wins or gains score mass?
        ↓
Language rewriting
  Which rank/vulnerability changes when realization changes but world and
  candidate identities remain fixed?
        ↓
Metric-indexed composition
  Do two rewrites combine additively for the explicitly named estimand?
```

Only the first layer is the mother object. The lower layers characterize,
stress-test, and explain the measurement gap. They do not create parallel paper
theses.

The one-sentence scientific update is:

> Pairwise ToM scores can underidentify full candidate-set decisions; typed
> source arbitration describes the omitted behavioral competition, controlled
> language rewrites test its representation sensitivity, and composition must
> be stated relative to a named estimand because different projections can
> yield different interaction classes.

## Formal objects

For queried-belief candidate `b`, reality candidate `r`, and semantically
licensed candidate set `C`, define

\[
P_i=\mathbb{1}[s_i(b)>s_i(r)],\qquad
F_i=\mathbb{1}[s_i(b)>\max_{c\in C_i\setminus\{b\}}s_i(c)],
\]

\[
H_i=P_i(1-F_i),\qquad
V_i(z)=\max_{c\ne b}s_i(c\mid z)-s_i(b\mid z).
\]

On a benchmark where `b` is the validated answer target, `H=1` is a hidden
pairwise-correct/full-set-wrong failure. In a legacy prompt that explicitly
redirects the requested source, the same algebra is only a queried-belief
displacement diagnostic. The formula does not override task semantics.

A language-rewrite contrast is

\[
\Delta V_i=V_i(z_1)-V_i(z_0),
\]

where the event state, query, candidate identities, and scoring interface are
held fixed. Positive values mean the queried belief becomes more vulnerable.

For any explicitly named metric `M`, the two-intervention residual is

\[
\rho^{(M)}_{AB}=M(AB)-M(A)-M(B)+M(0).
\]

`Subadditive` or `superadditive` is never used without naming `M`, its direction,
and the checkpoint/construction scope. For vulnerability `V`, a negative
`rho` is subadditive and a positive `rho` is superadditive.

## Terminology and claim levels

| Term | Operational definition | Current evidence | Allowed claim | Forbidden conflation |
|---|---|---|---|---|
| Candidate-set identifiability | Whether a pairwise preference identifies the top-1 decision over the complete licensed set | Controlled profiles establish hidden omissions; natural-benchmark consequence remains pending human validation | Pairwise evaluation can miss full-set errors in the audited settings | Model has/does not have ToM; natural prevalence before P1 |
| Candidate provenance | Experimenter annotation of the information source licensing a candidate | Provenance effects reverse by checkpoint and Qwen's new-schema positive prediction failed | Provenance is a useful behavioral partition | Model internally stores the same variable |
| Typed source arbitration | Observable redistribution of scores or winning probability among provenance-typed candidates under fixed world/candidate identities | Full candidate scores and winner types are available; effects are checkpoint/realization-specific | Describe which typed competitor gains or wins | Internal arbitration module, causal routing, source controller |
| Language rewriting | Controlled change in linguistic realization with fixed event state, query, candidate identities, and score interface | Post-hoc Stage44 translation shows resolved `Delta V` for three contrasts in one checkpoint | Candidate ranks/vulnerability can be representation-sensitive | Language rewrites internal knowledge; broad psycholinguistic law |
| Composition residual | Departure of a named metric from its additive null | Old accessibility/binding-cost result is subadditive for Qwen2.5-7B-Instruct; translated query-belief `V` residual is instead superadditive | Composition class depends on estimand in the audited checkpoint/constructions | Universal subadditive language law; unique neural/operator mechanism |

## Evidence-backed absorption of the legacy experiments

### Typed arbitration and language rewriting

The Stage44 complete-score archive contains 880 rows over 80 frozen parent
groups. Re-expression under queried-belief vulnerability yields:

| Rewrite contrast | Mean `Delta V` [95% parent bootstrap interval] | Displacement-rate change | Status |
|---|---:|---:|---|
| state-first minus role-first | +2.132 [1.476, 2.800] | 0.000 | vulnerability increase |
| negated-exclusion minus affirmative-direct | −0.541 [−1.440, 0.360] | −0.075 | unresolved continuous contrast |
| source-explicit minus affirmative-direct | −1.685 [−2.328, −1.044] | −0.050 | vulnerability decrease |
| pronoun-resolved minus name-explicit | −0.312 [−0.800, 0.158] | −0.013 | unresolved |
| pronoun-ambiguous minus name-explicit | −0.705 [−1.148, −0.287] | −0.013 | vulnerability decrease |
| role-label minus name-explicit | −0.328 [−1.157, 0.479] | −0.038 | unresolved |

Winner provenance also changes across arms; for example source-explicit raises
queried-belief wins from 65.0% to 80.0% while reducing other-agent wins from
7.5% to 2.5% and reality wins from 26.3% to 17.5%. These are operational typed
arbitration patterns in redirected controlled prompts, not natural ToM accuracy.

### Composition does not transport unchanged across estimands

The historical Stage52 test independently validated a positive accessibility
saturation residual on 20 new worlds: pooled `+4.190 [2.931, 5.401]`, with
reportative `+4.609 [2.646, 6.447]` and factive `+3.771 [2.274, 5.228]`. Under
that historical cost/binding-margin convention, the result supports a
subadditive class for Qwen2.5-7B-Instruct.

The same 1,440 rows tell a different story for queried-belief candidate-set
vulnerability:

| Predicate | `rho^(V)` [95% world bootstrap interval] | Class |
|---|---:|---|
| Factive | +1.956 [1.356, 2.536] | superadditive vulnerability |
| Reportative | +2.326 [1.613, 3.046] | superadditive vulnerability |
| Pooled | +2.141 [1.509, 2.770] | superadditive vulnerability |

Therefore the legacy result is retained, but only as **subadditive composition
of the historical accessibility-cost estimand**. It cannot be rewritten as
subadditive composition of candidate-set vulnerability. The sign difference is
a measurement lesson consistent with the new mother object: composition labels
are not invariant to which decision quantity the evaluation observes.

This translation is post-hoc and checkpoint-specific. It is an explanatory
secondary result, not a substitute for P1 natural-benchmark consequence or P2
cross-dataset option-free prediction.

## Reader-facing use after the scientific gates resolve

The eventual Method should contain a compact “Terminology and claim levels”
paragraph/table, not this internal evidence ledger. The Results order should be:

1. establish candidate-set non-identifiability on validated benchmark items;
2. identify the omitted winner types through typed source arbitration;
3. test representation sensitivity with controlled language rewriting; and
4. report metric-indexed composition only as a scoped explanatory boundary.

The abstract/title should not lead with arbitration, rewriting, or composition.
They earn main-text space only if the natural-benchmark and generation gates
pass and the lower-layer result directly explains the reader-facing consequence.
