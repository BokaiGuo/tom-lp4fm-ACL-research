# Negative-result diagnosis and repair record

This is a research-asset record, not manuscript text.

## 1. Mistral location-only mapping failure

The frozen four-token run mapped 639/720 outputs (88.75%). Inspection of all
81 failures showed incomplete action continuations such as “Nora will look” or
“Mia will look for the pencil”; they did not contain a candidate location.
This was not a candidate alias or parser failure. A max-16-token replay mapped
all 81/81 original failures and all 720/720 rows in the full replay. The frozen
four-token result remains unchanged; max-16 is a post hoc output-budget
sensitivity and repair.

## 2. Why the option-free prediction gate is negative/model-conditional

The diagnostic decomposes generation errors conditional on the full-set score
winner. On the frozen bridge:

- Qwen: generation error is 14.3% when a hidden failure is present versus
  27.7% when it is absent; the risk difference is negative.
- Llama: 11.1% versus 7.2%; the direction is positive but small.
- Mistral: only 8 hidden failures, so the interval is very wide.
- Phi: 33.3% versus 13.7%; positive, but not enough for a cross-model law.

The Qwen negative direction persists across the three language axes in the
location-only run; it is not explained by one rewrite arm. The failure is
therefore not a generic formatting bug. It identifies a measurement boundary:
forced candidate scoring and free greedy generation are model-dependent
decision interfaces. A full-set score winner does not universally predict the
source selected by option-free generation.

## 3. Repair actions

- Repaired the Mistral output-budget failure with a separately labeled
  max-16 sensitivity; did not overwrite the frozen max-4 result.
- Added a diagnostic decomposition script and saved the complete report in
  `results/coling2027/fresh_bridge_replication_20261009/negative_result_diagnosis.json`.
- Running a full Qwen max-16 replay to test whether its negative direction is
  also a token-budget artifact. It completed with the same mapped source kind
  on all 720 rows and the same -16.54 pp risk estimate; the negative direction
  therefore persists after the budget repair.

## 4. What was and was not solved

- Solved: Mistral's 88.75% mapping failure was an output-budget artifact; the
  max-16 repair reaches 100% mapping.
- Not a software bug: Qwen's negative hidden-failure risk survives max-16 and
  has identical mapped source decisions on all rows. It is a genuine boundary
  between forced candidate scoring and free generation for this checkpoint.
- Not a pooled law: Llama, Mistral, and Phi show different directions or weak
  identification. The correct resolution is to demote the cross-model
  prediction claim, not to select a prompt that makes every model positive.

## 5. Claim boundary

The scientifically valid resolution is not to force a pooled positive gate.
The evidence supports a scoped statement: candidate-set vulnerability is
reproducible in forced scoring, while its relationship to option-free output
errors depends on the model and generation interface.
