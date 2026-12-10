# Four-model candidate scoring to option-free generation verdict

Date: 2026-10-09
Status: completed controlled experiment; manuscript and submission package unchanged.

## Decision

The newly resolved Phi-3.5-mini-instruct checkpoint passes the frozen
output-level hidden-failure gate. Across the full four-model panel, however,
the conjunction fails because Llama-3.2-3B-Instruct remains below the frozen
confidence-bound thresholds. The correct conclusion is therefore
`typed_output_hidden_capture_partial_or_model_conditional`.

More importantly, the complete evidence distinguishes two claims that had been
too easy to conflate:

1. **Pairwise correctness can coexist with a wrong option-free output.** This
   frozen gate passes for Qwen, Mistral, and Phi, but not Llama.
2. **A discrete full-set hidden-failure flag predicts which pairwise-correct
   items will generate an error.** This descriptive risk difference is resolved
   positive only for Llama. It is not portable across the four models.

Thus candidate-set scoring exposes a real omission in pairwise evaluation, but
the full-set winner is not a universally valid surrogate for option-free model
behavior.

## Frozen Phi execution

- Model revision: `2fe192450127e6a83f7441aef6e3ca586c338b77`.
- Precision: unquantized bfloat16 for both scoring and generation.
- Manifest: 720 unique rows, 120 parent groups, 20 crossed worlds.
- Exact contexts: 1,024 or 2,048 Phi tokens on every row.
- Candidates: four distinct complete three-token sequences on every row.
- Manifest SHA-256:
  `1e5d366222a7893fbf131f194f10e1f46dc532eef7479312e048a97108606b0a`.
- Score-file SHA-256:
  `8f28d6d4f2bb584fdd3a87817b4c19044af6f0ab28feeb65dd24046b9ee5959f`.
- Generation-file SHA-256:
  `b08bd31bc390c45b938a618b5bf5b8e55da0bcc6f0d1fd6c1194d3f597324374`.
- All 720 Phi generations map uniquely to one complete candidate.

## Interface ladder

All intervals use 20,000 bootstrap resamples of the 20 crossed worlds. Rows and
surface variants are not treated as independent observations.

| Model | Pairwise accuracy | Full-set accuracy | Generation accuracy | Hidden failure given pairwise correct | Score/generation disagreement | Wrong generation given pairwise correct | Output gate |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Qwen2.5-7B-Instruct | 69.58% | 57.22% | 62.64% | 17.76% | 27.78% | 16.17% [11.32, 20.59] | pass |
| Llama-3.2-3B-Instruct | 67.50% | 43.19% | 85.83% | 36.01% | 52.92% | 8.85% [3.89, 15.01] | fail |
| Mistral-7B-Instruct-v0.3 | 88.19% | 85.42% | 61.25% | 3.15% | 31.81% | 31.81% [25.89, 38.06] | pass |
| Phi-3.5-mini-instruct | 80.28% | 76.11% | 70.83% | 5.19% | 20.00% | 16.44% [11.36, 21.33] | pass |

The Phi high-margin result is 14.90% [9.89, 19.89], so its pass is not driven
only by near-tie pairwise scores. Among its 95 wrong outputs conditional on
pairwise correctness, 89 are reality and 6 are other-agent answers.

## Does the full-set audit predict generation errors?

The program-level risk-difference estimand was applied descriptively to this
controlled bridge:

\[
\Pr(Y=1\mid H=1,P=1)-\Pr(Y=1\mid H=0,P=1).
\]

It was not part of the frozen controlled-bridge pass/fail gate and is not
reported as confirmatory evidence.

| Model | Pairwise-correct H=1 rows | Pairwise-correct H=0 rows | Error risk if H=1 | Error risk if H=0 | Risk difference |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 89 | 412 | 13.48% | 16.75% | -3.26 pp [-12.52, 7.80] |
| Llama-3.2-3B-Instruct | 175 | 311 | 17.14% | 4.18% | +12.96 pp [2.59, 25.77] |
| Mistral-7B-Instruct-v0.3 | 20 | 615 | 40.00% | 31.54% | +8.46 pp [-23.64, 31.41] |
| Phi-3.5-mini-instruct | 30 | 548 | 20.00% | 16.24% | +3.76 pp [-15.60, 24.45] |

Only Llama has a resolved positive interval. Qwen's point estimate is negative;
Mistral and Phi are imprecise because full-set hidden failures are rare in
their pairwise-correct strata. This falsifies any claim that the binary `H`
indicator is already a model-portable generation-risk diagnostic on the
controlled data.

## Scientific consequence

The strongest supported object is now a hierarchy of decisions rather than a
single supposedly privileged metric:

```text
pairwise continuation preference
    -> complete candidate-set winner
    -> option-free generated answer
```

Every arrow can disagree, and the disagreement rate is model dependent. This
is consistent with prior work showing task-format and scoring-method
sensitivity, but our experiment holds the story and candidate meanings fixed
and decomposes the two transitions separately. The terminology decision is
recorded in `coling2027_interface_terminology_ledger_20261009.md`.

This result strengthens the need for the natural P6/P7 program rather than
completing it. P6 must establish that candidate-set expansion changes a real
benchmark comparison. P7 must test, without refitting across datasets, whether
continuous vulnerability plus provenance and baselines predicts option-free
errors. The controlled result makes P7 genuinely discriminating: a universal
binary-H story is now a live falsified rival, not an assumed outcome.

## Allowed and forbidden claims

Allowed now:

- pairwise correctness misses output errors in three named model profiles;
- complete candidate scoring and option-free generation disagree substantially
  in all four named profiles;
- the discrete hidden-failure indicator's predictive association is
  model-dependent on this controlled dataset;
- Phi independently passes the frozen output-level gate in bfloat16.

Forbidden now:

- candidate-set scoring universally predicts free-generation errors;
- the controlled location task establishes naturalistic ToM validity;
- score/generation disagreement identifies an internal mechanism;
- model architecture causes the observed differences;
- the four named checkpoints represent unrestricted model-family generality.

## Evidence

- Protocol: `docs/research/coling2027_phi35_generation_bridge_protocol_20261009.md`
- Frozen manifest decision:
  `results/coling2027/phi35_generation_bridge_20261009/manifest_decision.json`
- Four-model machine verdict:
  `results/coling2027/phi35_generation_bridge_20261009/four_architecture_decision.json`
- Phi complete-sequence scores:
  `runs/coling2027_phi35_generation_bridge_20261009/phi35_complete_sequence_scores.csv`
- Phi option-free generations:
  `runs/coling2027_phi35_generation_bridge_20261009/phi35_greedy_generations.csv`

