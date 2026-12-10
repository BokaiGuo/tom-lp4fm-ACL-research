# Qwen language-factor diagnosis of the remaining negative result

This is a research-only analysis of the already frozen 720-row
query-aligned, complete-sequence Qwen bridge. It does not alter scores,
generation labels, the pooled gate, the manuscript, or the submission package.

## What drives the negative result

The error is concentrated in the `object_decoy` topology and is not explained
by coreference wording alone:

| frozen language factor | object-decoy pairwise-correct | generation errors | error rate |
| --- | ---: | ---: | ---: |
| `name_explicit` | 25 | 19 | 76.0% |
| `pronoun_ambiguous` | 17 | 13 | 76.5% |
| `role_first` | 4 | 4 | 100.0% |
| `state_first` | 11 | 9 | 81.8% |
| `affirmative_direct` | 30 | 28 | 93.3% |
| `negated_exclusion` | 3 | 2 | 66.7% |

The matched `role_decoy` control has zero generation errors in every listed
language arm. `role_object_decoy` is also substantially more stable, with
errors only in the `affirmative_direct` and `role_first` arms. Thus the most
supported explanation is an interaction:

> object-level distractor topology makes the free-generation interface emit
> reality even when the complete candidate score favors the queried belief;
> affirmative/direct wording amplifies this vulnerability.

This is stronger than attributing the result to pronoun ambiguity, and it
matches the earlier observation that object-decoy errors are reality outputs,
not parser failures or unmapped continuations.

## Repair status

The explicit queried-belief suffix is a plausible interface intervention, but
the CPU smoke only has two completed paired rows: one `reality ->
queried_belief` change and one unchanged `reality` output. It is therefore a
candidate repair, not a validated fix. The required confirmation is a paired
720-row GPU run with the suffix held fixed and the same complete-sequence score
labels.

Machine-readable output:

`results/coling2027/fresh_bridge_replication_20261009/qwen_complete_language_factor_negative_diagnosis.json`

