# Non-human work completion record

Date: 2026-10-09. This is a research-asset report, not manuscript text.

## Completed

- Fresh item-disjoint controlled bridge: 20 worlds, 720 rows, complete
  three-token scoring, bf16, four frozen model identities.
- Model-conditional landscape with clustered bootstrap and leave-one-world-out
  intervals: `results/coling2027/fresh_bridge_replication_20261009/model_conditional_landscape.json`.
- Complete fresh greedy generation and output-level analysis for Qwen,
  Llama, and Mistral. The combined gate remains negative; this is not a
  general option-free predictor.
- Controlled retrospective triage utility and reader-facing research-only
  displays, with the oracle/controlled claim boundary preserved.
- Frozen language-rewrite analyses covering description order,
  negation/evidence, provenance-bearing versus matched-generic controls, winner
  provenance, vulnerability, and the checkpoint-specific composition residual.
- Format-robustness protocol and runner for `location_only`, with the input
  manifest and invariants frozen.
- Refreshed 44-artifact environment lock and pinned package lock. The refresh
  records the current driver failure as unavailable rather than inheriting a
  stale GPU-positive status.
- Repository test suite: 139 passed, 2 skipped.

## Explicitly incomplete or blocked

- Phi fresh generation: completed 720/720 after the GPU driver recovered; its
  scores and generations were merged and included in the four-model analysis.
- `location_only` robustness scoring: all four models completed 720/720 on the
  host GPU using a verified-equivalent batch implementation. The preregistered
  gate fails for Mistral because mapping coverage is 88.75%; Qwen, Llama, and
  Phi have 100% coverage. See
  `results/coling2027/fresh_bridge_replication_20261009/location_only_robustness_comparison.json`.
- Mistral diagnosis/repair: all 81 original unmapped cases were replayed with
  `max_new_tokens=16`; all 81 then mapped to a candidate, and the full 720-row
  repair sensitivity reached 100% mapping. This is recorded as a post hoc
  output-budget sensitivity, not a replacement for the frozen 4-token gate.
- Qwen budget sensitivity: a complete 720-row `max_new_tokens=16` replay left
  the mapped source decision unchanged on every row and retained the negative
  -16.54 pp hidden-failure risk difference. This negative result is therefore
  a model/interface boundary, not an output truncation bug.
- Legacy bf16 precision-parity rerun: GPU blocked.
- All natural FANToM/OpenToM annotation, adjudication, model scoring, ranking
  reversal, and cross-dataset option-free prediction: blocked on genuine human
  observations, not replaced by code or model-based annotation.

## Claim boundary

The strongest licensed computational claim remains that candidate-set
vulnerability is reproducible but model-conditional on the named controlled
bridge. No natural-benchmark prevalence, universal source-routing law,
benchmark-decision reversal, or held-out generation-prediction success is
claimed.
