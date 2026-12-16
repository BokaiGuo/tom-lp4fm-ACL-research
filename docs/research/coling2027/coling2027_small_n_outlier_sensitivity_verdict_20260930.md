# COLING 2027 small-N and outlier-sensitivity verdict

## Decision

The 40-world conclusions are not driven by any single crossed world in the four
tested Instruct checkpoints. Across all 12 model-by-axis cells, deleting any one
world preserves the sign of the aggregate interaction. For all seven cells
whose full world-bootstrap interval excludes zero, every one of the 40
leave-one-world-out intervals preserves the same positive or negative class.

This supports robustness to single-world omission. It does not establish
model-family generality or a causal mechanism.

## Scope and alignment

- Models: Qwen2.5-7B-Instruct, Qwen2.5-3B-Instruct, Qwen3-0.6B, and
  Llama-3.2-3B-Instruct.
- Axes: description order, reference form, and negation/evidential wording.
- Sampling unit: crossed world (`n=40`), after averaging the 1024- and
  2048-token interaction within each world.
- Estimand: queried-belief log probability minus the strongest typed competitor,
  reduced to the joint-minus-average-single topology interaction.
- All four score files contain the same frozen stimulus IDs and prompt hashes.
- Each leave-one-world-out bootstrap uses 20,000 world resamples of the
  remaining 39 worlds.

## Main sensitivity findings

| Model | Axis | Full mean | Full 95% world-bootstrap CI class | LOO mean range | Same-sign worlds | Full CI class preserved |
|---|---|---:|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | Description order | +7.257 | positive | [+7.003, +7.389] | 40/40 | 40/40 |
| Qwen2.5-7B-Instruct | Reference form | -0.309 | includes zero | [-0.456, -0.187] | 23/40 | 40/40 |
| Qwen2.5-7B-Instruct | Negation/evidence | +4.017 | positive | [+3.869, +4.131] | 39/40 | 40/40 |
| Qwen2.5-3B-Instruct | Description order | +2.390 | positive | [+2.273, +2.492] | 34/40 | 40/40 |
| Qwen2.5-3B-Instruct | Reference form | +0.058 | includes zero | [+0.026, +0.090] | 22/40 | 40/40 |
| Qwen2.5-3B-Instruct | Negation/evidence | +0.063 | includes zero | [+0.025, +0.109] | 21/40 | 40/40 |
| Qwen3-0.6B | Description order | +0.676 | positive | [+0.589, +0.734] | 29/40 | 40/40 |
| Qwen3-0.6B | Reference form | -1.689 | negative | [-1.762, -1.626] | 38/40 | 40/40 |
| Qwen3-0.6B | Negation/evidence | -0.661 | negative | [-0.710, -0.602] | 31/40 | 40/40 |
| Llama-3.2-3B-Instruct | Description order | -0.090 | includes zero | [-0.146, -0.026] | 22/40 | 40/40 |
| Llama-3.2-3B-Instruct | Reference form | -0.173 | includes zero | [-0.279, -0.123] | 27/40 | 39/40 |
| Llama-3.2-3B-Instruct | Negation/evidence | -0.522 | negative | [-0.603, -0.477] | 32/40 | 40/40 |

The one Llama reference-form omission that changes interval class concerns a
full null/boundary diagnostic, not a positive transport claim. Every non-null
cell is 40/40 stable.

## Concentration diagnostics

- The largest single-world absolute share across all 12 cells is 13.41%, in the
  Llama reference-form null cell.
- For the three positive Qwen-lineage description-order cells, the largest
  single-world absolute shares are 5.92%, 6.38%, and 10.43%.
- Their top-four absolute shares are 19.20%, 22.66%, and 30.30%, respectively.
- The Qwen2.5-7B description-order effect is positive in every world; its
  negation/evidence effect is positive in 39 of 40 worlds.

These diagnostics reject a single-world-dominance explanation. They do not
turn 40 synthetic worlds into population-level psycholinguistic evidence.

## Cross-family boundary

The Llama description-order result remains a null interval after every possible
single-world omission (40/40). Therefore the failure of positive description
transport to Llama is not attributable to one anomalous world. The admissible
claim remains: positive description-order transport was observed within the
tested Qwen Instruct checkpoints, not across the tested model families.

## Artifacts

- `results/coling2027/small_n_outlier_sensitivity_20260930/world_effects.csv`
- `results/coling2027/small_n_outlier_sensitivity_20260930/leave_one_world_out.csv`
- `results/coling2027/small_n_outlier_sensitivity_20260930/small_n_sensitivity_summary.csv`
- `results/coling2027/small_n_outlier_sensitivity_20260930/world_effect_scatter.{pdf,svg,png}`
- `results/coling2027/small_n_outlier_sensitivity_20260930/leave_one_world_out_ranges.{pdf,svg,png}`
- `results/coling2027/small_n_outlier_sensitivity_20260930/small_n_sensitivity_decision.json`
- Generator: `scripts/build_coling_small_n_sensitivity.py`

All generated artifacts reproduced byte-for-byte on a deterministic rerun. The
PNG previews were visually inspected for clipping, overlap, scale, and label
legibility.

