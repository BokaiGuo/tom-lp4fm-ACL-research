# Cross-model negative-result diagnosis

Research-asset record only.  Frozen score files, manuscripts, and submission
packages are unchanged.

## Diagnostic question

For each named model, does the negative or unstable generation result come from
the candidate-set score, from the answer-format suffix, or from output mapping?
The paired comparison holds the 720 score rows and hidden-failure labels fixed
and changes only the generation interface from the frozen wording to
`location_only`.

## Findings

| model | frozen risk difference | `location_only` risk difference | mapped rows | source decisions changed | diagnosis |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-7B | −13.44 pp | −16.54 pp | 720/720 | 6/720 | not a mapping failure; negative direction is stable to suffix and is the previously diagnosed source-conflict/topology mixture |
| Llama-3.2-3B | +3.95 pp | +14.86 pp | 720/720 | 5/720 | not negative; wording changes the magnitude, so the bridge is interface-sensitive but directionally positive on both variants |
| Mistral-7B | +21.76 pp | +2.10 pp (frozen 4-token output) | 639/720 | 7 mapped decisions; 81 unmapped | apparent collapse is primarily an output-budget/mapping artifact; max-16 maps all 720 and returns +1.94 pp |
| Phi-3.5-mini | +19.62 pp | +26.81 pp | 720/720 | 5/720 | positive direction is stable; no repair is needed for this interface |

The Mistral max-16 paired repair is especially diagnostic: among the 81
previously unmapped rows, 80 map to queried belief and one to reality; only two
already-mapped rows change source.  The repaired estimate is therefore not a
new score result and does not rescue the frozen four-token preregistration, but
it does identify the engineering cause of the apparent negative collapse.

## Remaining genuine negative boundary

The only robust pooled negative direction in the ordinary frozen bridge is
Qwen's `−13.44 pp` (and `−16.54 pp` under `location_only`).  Its mapping is
100%, and the suffix changes only 6/720 source decisions, so output formatting
does not explain it.  Existing topology strata show zero hidden failures in
Qwen's object-decoy cell and very high non-hidden generation error; this is the
source-conflict/interface mixture already repaired by the query-aligned
complete-sequence control.  That control improves the estimate to `+5.67 pp`,
but its CI still crosses zero.

Mistral's negative role+object-decoy stratum (`−10.09 pp` in the 4-token
variant) is not a pooled law: it has only two hidden failures versus 220
pairwise-correct rows.  The max-16 repair remains near zero (`−10.09 pp` in
the same sparse stratum), so this is a model/topology conditional boundary,
not a formatting defect to erase.

## Decision

The negative results split into three classes:

1. **Explained interface artifact:** Mistral's four-token unmapped outputs.
2. **Explained source-conflict mixture:** Qwen's pooled negative direction.
3. **Retained scientific boundary:** sparse Mistral topology cells and the
   still-cross-zero pooled query-aligned Qwen repair.

No post-hoc subset is promoted to a universal positive predictor.  The
machine-readable paired diagnosis is
`results/coling2027/fresh_bridge_replication_20261009/generation_interface_variant_diagnosis.json`,
and the Mistral budget diagnosis is
`results/coling2027/fresh_bridge_replication_20261009/mistral_max16_interface_diagnosis.json`.
