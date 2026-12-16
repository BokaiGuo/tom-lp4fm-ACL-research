# Query-source explicit interface smoke (2026-10-10)

This research-only smoke test probes the remaining Qwen object-decoy negative
result. The score rows, checkpoint, candidate labels, and world are held fixed;
only the generation suffix changes from the frozen wording to:

> Answer only the queried character's believed location. Do not answer the
> actual location or another character's belief.

The host has no usable CUDA device, so the run used CPU float16 generation and
is not evidence for the frozen GPU bridge or its preregistered gate.

## Completed paired rows

Two rows from the same object-decoy world completed before the run was stopped.
The frozen interface emitted `reality` on both rows. The explicit-target
interface emitted `queried_belief` on one row and `reality` on the other: one
of two source decisions changed (`reality -> queried_belief`). Both outputs
were mapped uniquely, so this is not a parser or unmapped-output repair.
The changed row used the `name_explicit` realization; the unchanged row used
the `pronoun_ambiguous` realization. This small contrast points to a concrete
follow-up cause—reference realization may gate how much the explicit target
suffix helps—rather than showing a topology-only repair.

The result is directional but deliberately weak: `n=2`, CPU-only, and no
confidence interval. It supports running the intervention on the full paired
720 rows when the GPU runtime is restored; it does not justify replacing the
frozen bridge or claiming a universal repair.

## Interpretation

The smoke is consistent with a generation-interface contribution to the
object-decoy negative result. It does not eliminate the topology-conditional
score/generation dissociation already observed under query-aligned,
complete-sequence scoring. The remaining scientific test is therefore a
paired, GPU, full-720-row comparison with the same frozen source labels and no
post-hoc exclusion of object-decoy rows.

Machine-readable output:

`results/coling2027/fresh_bridge_replication_20261009/qwen_query_source_explicit_cpu_8_smoke_analysis.json`

