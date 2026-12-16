# Goodfire-inspired E1 engineering smoke — 2026-11-22

## What ran

The existing fail-closed joint scoring/activation extractor was run on the
frozen Qwen2.5-7B-Instruct checkpoint (`a09a35458c702b33eeacc393d103063234e8bc28`)
with one discovery world (`ACL27-D-001`). The run used the RTX 5060 Ti,
PyTorch 2.8.0+cu128, bfloat16, microbatch 1, and CPU offload for the
checkpoint. No parameter updates occurred.

The run produced 8 real rows (four candidate continuations for two frozen
fractional rows), 28 residual-stream arrays, and 28 post-gating MLP
intermediate arrays. The largest captured activation has shape 8 × 18,944;
all arrays were finite and aligned with the behavioral rows.

## Evidence boundary

This is `real_data_exploratory_smoke` with `claim_eligible=false` and
`scientific_gate_verdict=null`. The exploratory association summary reports
large absolute Pearson values for some units, but this is expected to be
unstable with eight rows and must not be read as neuron discovery, source
binding, or a mechanism result. No unit was promoted and no locked test was
used.

The canonical 2026-11-20 contract currently stores an older hash for the
design contract. To avoid changing the canonical contract, the smoke used a
temporary hash-corrected copy; the run manifest records the resulting input
hashes. A claim-eligible E1 run must first freeze and externally timestamp a
new consistent contract, then rerun from discovery through locked test.

## Artifacts

- Protocol: `docs/research/acl2027_goodfire_neuron_gate_mechanism_plan_20261122.md`
- Raw smoke run: `runs/acl2027_goodfire_e1_smoke_qwen_20261122/`
- Exploratory summary: `results/acl2027/goodfire_e1_smoke_qwen_20261122.json`
- Existing extractor: `scripts/run_acl2027_fresh_joint_scoring_activations.py`
- Summary analyzer: `scripts/analyze_acl2027_goodfire_e1_smoke.py`

## Next experiment

The next admissible step is a timestamped E1 discovery run with enough
world-disjoint rows to fit the pre-registered held-out unit-prediction test,
followed by E2 layerwise non-additivity. Clamp intervention (E3) is gated on
that promotion test; it should not be used to rescue a failed behavioral or
external-prediction gate.
