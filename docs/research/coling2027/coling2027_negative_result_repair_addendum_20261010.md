# Negative-result repair addendum

Research-asset record only.  No manuscript, submission package, or frozen
preregistered result was changed.

## What caused the negative pooled result

The original Qwen source-conflict bridge intentionally paired
`instruction_target_kind=other_agent` with
`query_target_kind=queried_belief`.  That is not a single ordinary generation
interface.  In its `object_decoy` stratum, the full candidate-set score had no
hidden failures while almost every pairwise-correct row generated a
non-query-relative answer.  Pooling that stratum with role-bearing strata
therefore produced the strong negative estimate (`−16.54 pp`, max-16 greedy).
Beam decoding changed only 14/720 source decisions and retained a negative
estimate (`−10.75 pp`), ruling out greedy truncation as the main cause.

## Repairs completed

1. **Target-interface repair.**  The same 20 worlds and 720 structural cells
   were rebuilt with `instruction_target_kind=query_target_kind=queried_belief`.
   All 720 generations mapped uniquely.  The single-token estimate moved to
   `+1.01 pp` (CI `[−14.90, +21.80]`).
2. **Score-interface repair.**  The same query-aligned rows were rescored with
   complete autoregressive candidate sequences.  The replay finished 720/720
   despite the host NVML mismatch by using the no-cache allocator, one-row
   batches, 12 GiB GPU budget, and CPU offload.  The estimate moved to
   `+5.67 pp` (CI `[−10.24, +22.91]`), with 100% generation mapping.
3. **Output-budget repair for Mistral.**  The frozen four-token
   `location_only` variant had 639/720 mapped outputs.  A post hoc max-16
   sensitivity replay mapped all 81 previously unmapped rows, identifying
   incomplete natural-language continuation as the formatting failure.  This
   repairs the engineering interface but does not replace the frozen max-4
   gate.

## What remains negative or unresolved

The Qwen query-aligned pooled positive prediction gate remains closed: its
world-bootstrap interval crosses zero.  The complete-sequence topology strata
are conditional:

| topology | hidden failures | risk difference | 95% CI |
| --- | ---: | ---: | ---: |
| object decoy | 8 | +18.29 pp | [+4.48, +35.64] |
| role decoy | 14 | 0.00 pp | [0.00, 0.00] |
| role + object decoy | 25 | +5.44 pp | [−2.48, +17.53] |

Thus the valid repair is an interface- and topology-conditional explanation,
not a universal option-free predictor.  The complete machine-readable
diagnosis is
`results/coling2027/fresh_bridge_replication_20261009/generation_negative_result_repair_diagnosis_complete.json`.

## Evidence boundary

The repaired assets support a controlled claim that the original negative
direction was dominated by a source-conflict generation interface and that
complete-sequence scoring attenuates a single-token mismatch.  They do not
support a natural-benchmark prevalence claim, a cross-model generation law,
or a successful held-out option-free prediction gate.
