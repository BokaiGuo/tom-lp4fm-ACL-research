# Generation-negative result code audit (2026-11-21)

This audit separates implementation failures from genuine interface-conditional
behavior. It does not promote any exploratory variant to a preregistered gate.

## Findings

### 1. Mistral location-only gate failure is an output-budget failure

The frozen location-only run uses `max_new_tokens=4`. Mistral has 81/720
unmapped rows. The unmapped outputs are not malformed locations: they are
unfinished continuations such as `Mia will look`, `Sophia will look`, and
`Mason will look for`. The model has not reached the location candidate by the
four-token cutoff.

The separate max-16 replay maps 720/720 rows. Its output remains verbose in
many rows, but the candidate location is recoverable. This establishes a
concrete code/interface cause for the original Mistral mapping gate failure;
it does not replace the frozen max-4 result.

Evidence:

- `runs/coling2027_fresh_bridge_replication_20261009/mistral7b_location_only_generations.csv`
- `runs/coling2027_fresh_bridge_replication_20261009/mistral7b_location_only_max16_generations.csv`
- `results/coling2027/fresh_bridge_replication_20261009/format_robustness_status.json`

### 2. Qwen's location-only negative direction is not explained by mapping

Qwen's location-only max-16 and beam-4 variants retain a negative pooled
risk-difference direction after mapping is complete. Therefore the negative
direction is not caused by the 4-token truncation or by unmapped rows alone.
The topology-stratified profile shows that object-decoy rows are dominated by
reality errors even when the pooled hidden-score label does not fail.

Evidence:

- `results/coling2027/fresh_bridge_replication_20261009/negative_result_repair_diagnosis_beam4.json`
- `results/coling2027/fresh_bridge_replication_20261009/qwen_location_only_interface_strata_mapping_fixed.json`

### 3. Query-source wording changes the estimand's behavioral interface

The query-source explicit max-16 replay maps 719/720 rows and yields a positive
hidden-failure capture estimate (`0.388964...`, 95% bootstrap interval
`[0.200675, 0.535931]`) for the named Qwen checkpoint. The corresponding
location-only profile is negative. The controlled evidence therefore supports
an interface/topology conditionality diagnosis, not a universal generation law.

Evidence:

- `results/coling2027/fresh_bridge_replication_20261009/qwen_query_source_explicit_max16_bridge_analysis.json`
- `results/coling2027/fresh_bridge_replication_20261009/qwen_query_source_explicit_max16_mechanism.json`

### 4. Typed-choice repair is real but not universal

The Qwen typed-choice target interface removes observed source errors on the
720-row controlled bridge. This is a valid interface repair for that named
checkpoint and topology mix, but the neutral/fixed controls and other models
are not thereby repaired. The result must remain a conditional diagnostic.

Evidence:

- `results/coling2027/fresh_bridge_replication_20261009/qwen_typed_choices_target_v2_repair_verdict.json`
- `results/coling2027/fresh_bridge_replication_20261009/qwen_typed_choice_interface_factor_probe_20261010.json`

## GPU and activation-path check

After restoring the NVIDIA device nodes, a real one-world Qwen engineering
smoke completed on the RTX 5060 Ti with CUDA 12.8, PyTorch 2.8.0, bf16,
`no_grad`, zero optimizer steps, and matching pre/post checkpoint fingerprints.
It wrote eight rewrite-row chunks with residual-stream and post-gating-MLP
activations. The artifacts are explicitly `claim_eligible=false`.

Evidence:

- `results/acl2027/gpu_engineering_smoke_qwen_20261121/final/run_manifest.json`
- `results/acl2027/gpu_engineering_smoke_qwen_20261121/final/activation_index.json`

The same one-world, discovery-only smoke now completes for all four frozen
checkpoints, with zero parameter updates and the same non-claim status:

- `results/acl2027/gpu_engineering_smoke_llama_20261121/final/run_manifest.json`
- `results/acl2027/gpu_engineering_smoke_mistral_20261121/final/run_manifest.json`
- `results/acl2027/gpu_engineering_smoke_phi_20261121/final/run_manifest.json`

## Consequence for the research gates

The audit repairs the interpretation of the Mistral negative gate and confirms
that the Qwen negative direction is conditional rather than a simple parser
failure. It does **not** pass the formal gates: the original max-4 result stays
frozen, natural-data human validation is still absent, and the current
activation contract remains locally drafted and externally unauthorized.

During closure testing, the discovery-interface contract was found to reference
the pre-repair SHA of the primary activation contract. That stale reference was
updated. A repository-wide recursive input-hash audit then found and repaired
the same stale-reference chain in the design, dual-interface, Gate-B, Gate-C,
and evidence-registry contracts. The full relevant regression suite now passes
(`154 passed`), with zero remaining checked-in input-hash mismatches.

All four GPU smokes were rerun under the final hash-consistent execution
contract; their manifests record the same current contract SHA and remain
explicitly claim-ineligible:

- `results/acl2027/gpu_engineering_smoke_qwen_posthash_20261121/final/run_manifest.json`
- `results/acl2027/gpu_engineering_smoke_llama_posthash_20261121/final/run_manifest.json`
- `results/acl2027/gpu_engineering_smoke_mistral_posthash_20261121/final/run_manifest.json`
- `results/acl2027/gpu_engineering_smoke_phi_posthash_20261121/final/run_manifest.json`
