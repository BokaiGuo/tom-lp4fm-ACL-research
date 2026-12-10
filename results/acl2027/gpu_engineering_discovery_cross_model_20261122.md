# Cross-model discovery smoke: prompt-factor audit

Both runs are exploratory, discovery-only, real fixed-checkpoint GPU passes;
neither is claim-eligible or a formal gate result.

| model | task description | rows | P | F | H rate |
|---|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | minimal | 480 | .440 | .367 | .073 |
| Qwen2.5-7B-Instruct | source-complete | 480 | .900 | .867 | .033 |
| Llama-3.2-3B-Instruct | minimal | 480 | .763 | .558 | .204 |
| Llama-3.2-3B-Instruct | source-complete | 480 | .869 | .735 | .133 |

The direction is replicated across both checkpoints: source-complete wording
raises pairwise and full-set performance and lowers hidden-failure prevalence.
Therefore a pooled result that mixes task-description realizations can answer a
different question from a provenance-only effect. This is a concrete code/
interface-level confound to carry into the frozen confirmatory estimand.

Required follow-up before formal scoring: stratify or pre-register the
task-description factor, retain exact row-level surface features, and do not
retrofit this exploratory result into the locked-test claim.
