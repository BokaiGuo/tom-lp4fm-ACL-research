# Controlled generation negative-result repair record

This is a research-asset record only.  It does not alter the manuscript,
submission package, or the frozen preregistered bridge result.

## Diagnosis completed before the decoding sensitivity

The pooled Qwen `location_only` estimate remains negative after the max-16
output-budget replay: `-16.54 pp` (20-world bootstrap 95% CI
`[-22.64, -10.13]`).  The stratified audit identifies the source of that
negative direction:

| topology | pairwise-correct rows | hidden failures | generation error given hidden | generation error given no hidden | risk difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 514 | 56 | 12.50% | 29.04% | -16.54 pp |
| role decoy | 217 | 15 | 13.33% | 3.47% | +9.87 pp |
| object decoy | 117 | 0 | not identifiable | 98.29% | not identifiable |
| role + object decoy | 180 | 41 | 12.20% | 7.91% | +4.28 pp |

Thus Qwen's pooled negative value is not caused by a token-budget or mapping
failure.  It is driven by the `object_decoy` stratum, where no hidden full-set
failures occur but almost every pairwise-correct item produces a query-relative
generation error.  The role-aligned strata show the expected positive
direction, but their world-bootstrap intervals do not all clear zero.

The row-level target audit also confirms that this controlled bridge is an
intentional source-conflict interface: all 720 rows have
`instruction_target_kind=other_agent` while `query_target_kind=queried_belief`.
The preregistered outcome remains query-relative; this audit prevents the
source-conflict prompt from being mistaken for a query-aligned naturalistic
generation task.

## Repair decision

The valid repair is to separate the estimands by topology/interface rather
than pool incompatible generation regimes:

1. retain the frozen pooled Qwen result as a model/interface boundary;
2. report role-decoy and joint-role-object strata as exploratory conditional
   diagnostics;
3. do not replace the preregistered pooled gate with a post hoc positive
   subset;
4. use the beam-search replay only to test whether decoding policy changes the
   row-level source decisions.

The reusable stratification implementation is
`scripts/analyze_generation_interface_strata.py`, with machine-readable Qwen,
Llama, Mistral, and Phi reports under
`results/coling2027/fresh_bridge_replication_20261009/*interface_strata.json`.

## Decoding sensitivity result

The full Qwen beam=4 replay completed on the same frozen input hash and
candidate set.  It maps 720/720 rows.  Beam search changes the mapped source on
14/720 rows relative to greedy decoding, but does not remove the negative
direction:

- greedy max-16: `-16.54 pp`, CI `[-22.64, -10.13]`;
- beam=4: `-10.75 pp`, CI `[-18.90, -1.03]`.

The beam-stratified report still has zero hidden failures in `object_decoy`
and a 97.44% generation-error rate among its pairwise-correct, non-hidden
rows.  The role+object stratum becomes positive (`+14.04 pp`, CI lower bound
`+5.00 pp`), but the pooled negative estimate remains.  Therefore greedy
decoding contributes to magnitude but is not the primary cause; the dominant
boundary is the provenance-topology/interface mixture.

Machine-readable decoding comparison:
`results/coling2027/fresh_bridge_replication_20261009/qwen_location_only_beam4_vs_greedy_comparison.json`.
