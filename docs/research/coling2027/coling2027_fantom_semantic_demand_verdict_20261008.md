# FANToM semantic-demand cross-model verdict

Date: 2026-10-08
Decision: `aggregate_access_difference_not_polarity_robust`

## Frozen-gate outcome

- Generic-verification rival weakened: `false`
- Epistemic-family equivalence: `false`
- Post-hoc access contrast above 5 pp in both truth strata and both models: `false`

| Model | Generic-verification gate | Epistemic equivalence | Access > fact overall | Access > fact in both truth strata |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct (8-bit) | false | false | true | false |
| Llama-3.2-3B-Instruct (float16) | true | false | true | true |

## Inaccessible pool, conditional on frozen belief correctness

| Model | Evidence | Fact error | Access error | Answerability error | Access - fact | Answerability - fact | Access - answerability |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct (8-bit) | final | 17.27% [13.38%, 21.09%] | 35.82% [30.89%, 40.92%] | 14.43% [11.03%, 18.21%] | 18.56% [12.08%, 25.06%] | -2.84% [-8.38%, 3.05%] | 21.39% [16.46%, 26.45%] |
| Llama-3.2-3B-Instruct (float16) | final | 11.48% [8.19%, 14.90%] | 47.90% [41.87%, 53.93%] | 33.89% [28.72%, 39.42%] | 36.41% [30.53%, 42.62%] | 22.41% [17.03%, 28.05%] | 14.01% [10.08%, 18.04%] |

Intervals are 10,000-resample percentile intervals clustered by `conv_id`.
Each model covers 870 question sets and 10,440 semantic-demand score rows.

## Interpretation boundary

The frozen generic-verification rival is weakened only if both epistemic-minus-
fact contrasts have lower bounds above five percentage points in both models,
with positive error lower bounds for access and answerability in both truth
strata. Epistemic-family equivalence requires the entire access-minus-
answerability interval to lie within plus or minus five percentage points in
both models. A failed gate is retained as a scientific boundary, not converted
into a positive claim by a post-hoc aggregate.

Allowed: report the observed proposition-family and truth-polarity boundaries
for these two named checkpoints. Not allowed: a new phenomenon beyond FANToM's
`illusory ToM`, an internal or causal state-tracking mechanism, human-like ToM,
or unrestricted model-family generality.

## Evidence pointers

- Qwen analysis: `runs/coling2027_fantom_semantic_demand_20261008/qwen25_7b_instruct_full_8bit_analysis.json`
- Llama analysis: `runs/coling2027_fantom_semantic_demand_20261008/llama32_3b_instruct_full_fp16_analysis.json`
- Machine-readable verdict: `runs/coling2027_fantom_semantic_demand_20261008/cross_model_semantic_demand_verdict.json`
- Frozen protocol: `docs/research/coling2027_fantom_semantic_demand_protocol_20261008.md`
