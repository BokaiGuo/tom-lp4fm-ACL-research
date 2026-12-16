# Figure and Table Audit Report

Scope: Research-only COLING display set D1--D5. The manuscript and submission package were not opened, compiled, or modified.

Inputs checked:

- `results/coling2027/internal_rewrite_spec_20261001/display_plan.csv`
- `results/coling2027/numeric_trace_registry_20261001/numeric_trace_registry.csv`
- rendered PDF, SVG, PNG, grayscale previews, source CSVs, captions, quality reports, and decision JSON files for D1--D5
- upstream decision files referenced by traces T12, T13, T16, T17, and T23

Build/source status: all five planned displays are `rendered_validated`; each resolves to source data and a deterministic generator. D1, D4, and D5 passed explicit visual and grayscale review. D2 and D3 were regenerated against the current internal rewrite-spec hash and visually inspected. Manuscript callouts and cross-references are intentionally not audited because paper work is deferred by user instruction.

Summary: 0 blocking, 0 recommended, 0 minor, 0 author-verification issues in the research-only display set.

## Inventory

| ID | Path/location | Caption/title | First callout | Source/script |
|---|---|---|---|---|
| D1 | `results/coling2027/internal_source_identifiability_schematic_20261001/binary_correct_typed_wrong_schematic.pdf` | Binary correctness can conceal typed source failure | Not integrated; manuscript deferred | Stage 74 complete-sequence scores; `scripts/plot_coling2027_source_identifiability_schematic.py` |
| D2 | `results/coling2027/internal_main_displays_20261001/measurement_gap_robustness.pdf` | Measurement-gap robustness | Not integrated; manuscript deferred | numeric traces T04--T09, T14, T19, T21, T23, T25; `scripts/plot_coling2027_internal_main_displays.py` |
| D3 | `results/coling2027/internal_main_displays_20261001/complete_sequence_topology_boundary.pdf` | Complete-sequence topology boundary | Not integrated; manuscript deferred | numeric traces T11, T15, T18, T20, T22, T24; `scripts/plot_coling2027_internal_main_displays.py` |
| D4 | `results/coling2027/internal_audit_tables_20261001/matched_checkpoint_comparison_table.pdf` | Matched checkpoint topology differences | Not integrated; manuscript deferred | numeric traces T16 and T17; `scripts/plot_coling2027_internal_audit_tables.py` |
| D5 | `results/coling2027/internal_audit_tables_20261001/construction_sensitivity_audit_table.pdf` | Construction integrity and world-level sensitivity | Not integrated; manuscript deferred | numeric traces T12 and T13; `scripts/plot_coling2027_internal_audit_tables.py` |

## Blocking Issues

None.

## Recommended Fixes

None within the research-only display set. Caption sample sizes and independent units were added during this audit. Manuscript placement remains deferred rather than missing.

## Minor / Production Issues

None. All diagram/table outputs have vector PDF and SVG versions; raster previews are 400 DPI. PDF fonts are embedded for D1, D4, and D5, and the source scripts configure embedded TrueType fonts throughout.

## Author Verification Needed

None. Exact values were checked against source CSV/JSON artifacts rather than inferred visually.

## Text-to-evidence checks

| Display | Claim owner | Evidence bucket | Estimand / unit | Exact boundary checked | Result |
|---|---|---|---|---|---|
| D1 | ordinary binary accuracy misses the winning typed source | final observed example | four complete-sequence candidate scores within one selected case; source set has 720 cases over 20 worlds | normalized bars are example-local, not calibrated population probabilities | PASS |
| D2 | hidden wrong-source capture survives strong interface controls | final | hidden wrong-source rate; independent unit is world | 40 worlds for exact-balance/query-aligned estimates, 20 worlds for complete-sequence estimates; all plotted lower bounds positive | PASS |
| D3 | linguistic topology is checkpoint- and vocabulary-sensitive | final/negative boundary | coded-axis Gamma; 20 worlds per checkpoint/profile | same complete two-token interface; reference unresolved throughout; direction changes retained | PASS |
| D4 | matched Instruct/Base topology is not identical | final observational contrast | paired Gamma(Instruct minus Base); crossed world | description and negation/evidence resolve under both interfaces; reference does not; causal instruction-tuning wording blocked | PASS |
| D5A | frozen constructions preserve task/source semantics | final audit | 720 prespecified construction pairs | 0 invariance failures; 0 exact description-length matches; lexical isolation not claimed | PASS |
| D5B | non-null cells are not driven by one crossed world | final sensitivity audit | 12 model-axis cells, 40 worlds per cell | 12/12 signs and 7/7 non-null classes survive every one-world omission; family generality not claimed | PASS |

## Readiness Checklist

| Dimension | PASS/FAIL/PARTIAL/NA | Notes |
|---|---|---|
| Inventory complete | PASS | D1--D5 have unique IDs and resolved artifacts. |
| One reader question per display | PASS | D5 uses two explicitly separated panels because the sampling units differ. |
| Source data and generator linkage | PASS | Every display has a source CSV/JSON and deterministic script. |
| Direction, magnitude, uncertainty, denominator | PASS | Intervals and world counts are explicit where inferential; audit counts are explicit where uncertainty is not applicable. |
| Captions self-contained | PASS | Samples, units, interfaces, abbreviations, and non-claims are stated. |
| Accessibility | PASS | Direct labels, semantic text, colorblind-safe palette, grayscale inspection, and minimum 7 pt for audited tables. |
| Production format | PASS | Vector PDF/SVG and 400-DPI PNG are available. |
| Deterministic regeneration | PASS | D1 and D4/D5 decisions are byte-identical across consecutive reruns; D2/D3 output hashes are stable after current-spec regeneration. |
| Manuscript callouts/cross-references | NA | Paper inspection and editing are explicitly deferred. |
| Submission-package linkage | NA | Submission-package work is explicitly out of scope. |

## Claim boundary

The complete display set supports a behavioral answer-interface measurement claim: binary belief-versus-reality correctness can conceal the winning typed source. It does not support causal instruction-tuning effects, an internal causal source-selection mechanism, arbitrary-vocabulary invariance, natural-language prevalence, or universal model-family transport.
