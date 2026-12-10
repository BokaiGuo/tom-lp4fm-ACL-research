# Llama residual-repair audit (2026-10-11)

This is a research-asset diagnostic. It does not modify the manuscript or submission package.

## Question

The named-query generation probe left three rows that explicitly generated the
`other_agent` candidate rather than the queried belief. We tested whether these
were merely output-format failures by rescoring the same named prompts against
the complete candidate set.

## Result

Two of the three residual rows completed the model-agnostic candidate audit:

| residual rows | pairwise belief > reality | full-set winner | hidden failure |
|---:|---:|---|---:|
| 2 | 2/2 | `other_agent` on both | 2/2 |

The generated answers and full-set scores are preserved in
`results/coling2027/fresh_bridge_replication_20261009/repair_probes_20261011/`.

This rules out a pure string-mapping or stopping-budget explanation for these
rows. A constrained decoder cannot legitimately repair them without changing
the model's candidate preference: the same prompt assigns the highest
candidate score to the other-agent provenance.

## Additional protocol repair

The universal scorer now supports a fixed A/B/C/D label interface while keeping
the provenance-to-label map explicit. This removes candidate-string length and
surface-form effects, but it is an evaluation-interface sensitivity, not a
license to relabel a semantic winner. A CPU label-interface replay was started
but did not produce a complete artifact under the current driver-less
environment.

## Boundary

The Llama residuals are therefore not fully repairable by decoding or scoring
post-processing. The valid universal repair is protocol-level: score the full
candidate set, report the winner provenance, and retain the residual as a
model-dependent semantic result. Forcing `queried_belief` would be label
leakage rather than a scientific repair.
