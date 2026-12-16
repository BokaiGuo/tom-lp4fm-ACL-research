# Oral-level research object update after the four-model output bridge

Date: 2026-10-09
Current verdict: `argument_shaped`; not `oral_shaped` or `oral_ready`.

## One-sentence thesis

On fixed ToM stories and candidate meanings, a pairwise continuation preference
does not identify either the complete candidate-set winner or the option-free
generated answer, and the two resulting disagreements vary independently across
models; natural-benchmark and held-out predictive tests now determine whether
this is a field-relevant validity problem rather than a controlled-task artifact.

## What this is and is not about

This is not a paper about adding harder distractors or recovering a universal
source-provenance law. It is about whether common evaluation interfaces identify
the model decision that researchers intend to compare.

## Observable phenomenon

For the same controlled story and answer semantics, three interfaces yield
different decisions:

```text
pairwise belief-versus-reality preference
    -> full semantically typed candidate-set argmax
    -> option-free generated answer
```

Across Qwen2.5-7B-Instruct, Llama-3.2-3B-Instruct,
Mistral-7B-Instruct-v0.3, and Phi-3.5-mini-instruct:

- pairwise-correct/full-set-wrong prevalence ranges from 3.15% to 36.01% among
  pairwise-correct rows;
- full-set score winner and option-free generation disagree on 20.00% to 52.92%
  of rows;
- pairwise-correct wrong generation passes the frozen confidence-bound gate in
  Qwen, Mistral, and Phi but not Llama;
- the discrete full-set hidden-failure flag has a resolved positive generation-
  error risk difference only in Llama.

## Expert expectation that changes

The default evaluation intuition is that pairwise score, candidate-set argmax,
and short generation are noisy views of one stable latent answer and therefore
should mostly agree after obvious formatting artifacts are removed. The new
evidence rejects that intuition for these named controlled profiles: even
complete equal-length sequence scoring and exact mapped generation disagree
substantially, and the direction of diagnostic association is not portable.

The consequence is not that one interface is universally superior. It is that
an evaluation claim must specify which decision interface it identifies and
must validate any claimed bridge to another interface.

## Candidate scoped regularity

Under fixed story semantics, independent complete-sequence candidate scoring,
and exact-mapped short generation, interface disagreement remains nonzero in
all four named model profiles. Its magnitude and whether full-set vulnerability
predicts generation error are model dependent.

Known breaking boundary: a universal positive binary-H risk difference already
fails on the controlled profiles. The relationship can be null or negative even
when pairwise-correct wrong generation itself is common.

## Formal object and observables

- Pairwise pass: `P = 1[s(b) > s(r)]`.
- Full-set pass: `F = 1[s(b) > max_{c != b} s(c)]`.
- Hidden full-set failure: `H = P(1-F)`.
- Continuous vulnerability: `V = max_{c != b}s(c)-s(b)`.
- Generated error: `Y = 1[g != b]` after frozen exact mapping.
- Pairwise omission: `Pr(H=1 | P=1)`.
- Output omission: `Pr(Y=1 | P=1)`.
- Predictive diagnostic: `Pr(Y=1 | H=1,P=1)-Pr(Y=1 | H=0,P=1)` and the
  preregistered continuous/multivariable held-out predictors.

Forbidden conflations:

- `H` is not a latent cognitive state;
- provenance labels are experimenter annotations, not internal model variables;
- disagreement is not proof that one interface reveals the “true” answer;
- a model comparison is not an architecture-level causal effect;
- controlled output mapping is not naturalistic dialogue validity.

## Rival explanations and discriminators

| Rival explanation | Existing discriminator | Current status | Remaining decisive test |
|---|---|---|---|
| Single-token approximation creates the gap | Complete equal-length sequence scoring in multiple tokenizers/models | weakened | natural candidates with unrestricted but recorded tokenization |
| Option-order or option-ID bias drives the result | Candidates are independently scored continuations and never shown as an ordered option list | ruled out for scoring interface | counterbalanced human choice remains separate |
| Arbitrary distractors make full-set accuracy trivially lower | Matched generic controls and semantically typed candidates in controlled data | weakened, not closed naturally | two-validator natural candidate permission and adjudication |
| Full-set score is simply a better surrogate for generation | Four-model H-to-Y risk differences; only Llama resolves positive | rejected as a portable controlled claim | frozen continuous predictor trained on FANToM and tested on OpenToM |
| Prompt/template mismatch explains generation disagreement | Identical frozen generation suffix within each profile; no model-specific prompt tuning | weakened | native-chat robustness as preregistered secondary analysis, not rescue |
| Controlled stories do not represent established ToM benchmarks | no completed evidence yet | survives | P6 on FANToM and OpenToM after genuine human validation |

## Strongest falsifier

The oral-level escalation fails if either of the following occurs:

1. candidate-set intervention does not materially change any preregistered
   model comparison on the two human-validated natural datasets; or
2. the frozen FANToM-to-OpenToM predictor fails the held-out risk-difference,
   calibration, coverage, and baseline conjunction.

If both fail, the four-model controlled result remains a valid interface-
sensitivity diagnostic, but not a field-level evaluation method.

## Evidence ladder

| Claim tier | Current evidence | Verdict | Promotion gate |
|---|---|---|---|
| Pairwise scores omit complete-set winners | controlled multi-model complete-sequence experiments | supported for named profiles | human-valid natural candidate sets |
| Score/generation decisions disagree | four models, 720 rows each, 20-world bootstrap, exact mapping | supported for named controlled profiles | natural option-free outputs |
| Binary hidden failure predicts generation error | resolved positive only in Llama | not portable | frozen cross-dataset continuous/full audit predictor |
| Candidate-set audit changes benchmark conclusions | no natural scores yet | blocked | P6 human gate then four-model bf16 scoring |
| Audit has held-out predictive validity | no natural mapped generations yet | blocked | P7 FANToM-to-OpenToM no-refit conjunction |
| Internal typed routing mechanism | behavioral evidence only | forbidden | not required for the evaluation paper |

## Reader-facing evidence design

No new main-paper display is authorized yet because the central natural inputs
are absent. The first eventual display must answer one question: **does the
model conclusion change as the same human-valid item moves from pairwise to
full-set to option-free evaluation?** Its independent unit is conversation or
story, uncertainty is cluster bootstrap, and model-specific trajectories must
remain visible rather than pooled into a universal mean.

The controlled four-model ladder belongs in the main paper only if P6 or P7
passes; otherwise it is the centerpiece of the bounded controlled paper and
must explicitly show the Llama boundary and nonportable H-to-Y association.

## Terminology boundary

Use descriptive “decision disagreement across evaluation interfaces,” grounded
against task-format and scoring-method sensitivity work. Do not headline
“selection bias,” because no option IDs or positions are used. Do not headline
“choice-set effect,” which remains terminology-unverified for this exact LLM
object. See `coling2027_interface_terminology_ledger_20261009.md`.

## Immediate research state

- P9 model panel: complete and runtime verified.
- Controlled fourth-architecture bridge: complete; model conditional.
- P6/P7 implementations and preregistration: complete but no empirical natural
  result.
- Active external dependency: genuine human candidate construction, two blind
  validators, and third-human adjudication.
- Manuscript/submission package: intentionally unchanged by this research run.

