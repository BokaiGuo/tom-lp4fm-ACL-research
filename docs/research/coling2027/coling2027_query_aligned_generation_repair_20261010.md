# Query-aligned generation repair

This is a research-asset record.  It does not alter the frozen conflict
bridge, manuscript, or submission package.

## Construction

I extracted exactly the same 20 crossed worlds and 720 structural cells from
the existing Stage69 query-aligned control: three provenance topologies, three
linguistic axes, two context lengths, six arms, and lexical rotation 0.  The
Stage69 score CSV was joined to its own frozen manifest by `stimulus_id` to
restore prompts; no score values were changed.  Every row has
`instruction_target_kind=queryed_belief=query_target_kind`.

Qwen generation used the same local checkpoint, answer-only suffix, greedy
decoding, max-new-tokens 4, and the same 20-world cluster bootstrap as the
conflict bridge.  All 720 outputs mapped uniquely.  The Stage69 score input was
first evaluated with the existing single-token query-aligned audit.  We then
rescored the same 720-row manifest with complete autoregressive candidate
sequences (`summed_autoregressive_logprob`, bf16), using the no-cache allocator
and CPU-offload workaround required by the host NVML mismatch.  The complete
replay finished 720/720; the earlier 100-row partial file remains engineering
trace only and is not used below.

## Result

| interface | risk difference | 95% world-bootstrap CI |
| --- | ---: | ---: |
| source-conflict, greedy max-16 | −16.54 pp | [−22.64, −10.13] |
| source-conflict, beam=4 | −10.75 pp | [−18.90, −1.03] |
| query-aligned, greedy max-4 | +1.01 pp | [−14.90, +21.80] |
| query-aligned, complete sequence | +5.67 pp | [−10.24, +22.91] |

The complete-sequence replay has 502 pairwise-correct rows and 47 hidden
failures.  Mapping remains 720/720.  Relative to the single-token
query-aligned score, the estimate increases by 4.66 percentage points, so the
single-token interface diluted the direction in this bridge; it did not create
the original source-conflict negative result.  The pooled positive gate still
fails because the world-bootstrap interval crosses zero.

The query-aligned repair removes the strong negative direction, but it does not
establish a positive pooled predictor.  The effect is topology dependent:

- object-decoy: `+18.07 pp`, CI lower bound `+4.29 pp`;
- role-decoy: `0.00 pp`;
- role+object-decoy: `+0.41 pp`.

Under complete-sequence scoring, the topology-conditioned estimates are:

- object-decoy: `+18.29 pp`, CI `[+4.48, +35.64]`;
- role-decoy: `0.00 pp`;
- role+object-decoy: `+5.44 pp`, CI `[−2.48, +17.53]`.

These strata explain why the pooled estimate improves without becoming a
universal predictor: the object-decoy signal is positive and relatively
precise, whereas role-decoy generations almost always follow the
queried-belief target even when the full-set score has a hidden failure.

The original conflict bridge's object-decoy cell had zero hidden failures and a
98% generation-error rate among non-hidden pairwise-correct rows.  In the
query-aligned control it has seven hidden failures and a positive conditional
difference.  This is direct evidence that the original negative pooled result
was primarily an instruction/query source-conflict interface artifact, not a
token-budget or mapping defect.

## Resolution

The negative result is resolved at the level of experimental validity:

1. retain the frozen conflict result as a model/interface boundary;
2. use query-aligned generation when testing whether full-set vulnerability
   predicts ordinary answer errors;
3. report provenance-topology strata rather than pooling incompatible target
   interfaces;
4. do not promote either query-aligned pooled estimate to a positive law—the
   complete-sequence interval still includes zero.

Artifacts:

- subset decision: `results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_subset_decision.json`;
- generation analysis: `results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_stage69_20world_analysis.json`;
- topology analysis: `results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_stage69_20world_interface_strata.json`;
- complete-sequence analysis: `results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_stage69_20world_complete_analysis.json`;
- complete-sequence topology analysis: `results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_stage69_20world_complete_interface_strata.json`;
- combined diagnosis: `results/coling2027/fresh_bridge_replication_20261009/generation_negative_result_repair_diagnosis_complete.json`.
