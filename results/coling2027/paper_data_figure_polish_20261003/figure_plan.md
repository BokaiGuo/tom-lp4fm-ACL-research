# COLING quantitative figure polish plan

Scope: improve the three existing quantitative figures without changing data, row order, uncertainty, denominators, evidence tier, or scientific claims. Figure 1 is out of scope.

Visual target: `nature-clean`, with the interval-first clarity of a compact statistical forest plot.

## Measurement-gap robustness

- Conclusion: binary-correct but typed-wrong responses remain measurably positive across the displayed controls and checkpoint/profile replications.
- Evidence: `../internal_main_displays_20261001/measurement_gap_robustness_data.csv`.
- Design: a table-like control/checkpoint hierarchy beside a horizontal point-and-interval plot; direct percentage labels; stable checkpoint/profile colors.
- Integrity constraint: retain all 10 rows, their existing order, values, and 95% world-bootstrap intervals.

## Complete-sequence topology boundary

- Conclusion: the topology effects are contrast- and profile-dependent, rather than invariant.
- Evidence: `../internal_main_displays_20261001/complete_sequence_topology_boundary_data.csv`.
- Design: three aligned forest panels with panel-specific scales; filled markers for intervals excluding zero and open markers for intervals including zero.
- Integrity constraint: retain all six profiles, all three contrasts, the existing profile order, estimates, intervals, and axis ranges.

## Greedy-generation summary

- Conclusion: strict mapping and sequence agreement pass their frozen gates, while topology transfer is selective.
- Evidence: `../stage77_greedy_generation_20261001/mapping_and_agreement.csv` and `../stage77_greedy_generation_20261001/generation_topology.csv`.
- Design: replace filled bars with two point-and-interval tracks and row-specific gate ticks; use the same filled/open interval semantics in the topology panel.
- Integrity constraint: retain both interface metrics, both gates, all three topology contrasts, values, intervals, and order.

Image generation is intentionally skipped. These are fully anchored quantitative plots with deterministic source scripts; a generated bitmap would not improve evidential fidelity or reproducibility.
