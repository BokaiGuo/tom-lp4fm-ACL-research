# ACL 2027 research workspace

This directory separates claim-eligible research assets from historical mock
and exploratory code. The active research object is **source-policy identification, composition,
and transfer measured by the exact full-candidate-set winner under frozen
checkpoints**; error-complete mechanism analysis is conditional supplementary work. The project does not
perform pre-training, continued pre-training, fine-tuning, LoRA, or weight
editing.

## Active sources of truth

- Active protocol (behavioral mainline, 2026-11-22):
  [`../docs/research/acl2027_behavioral_mainline_protocol_20261122.md`](../docs/research/acl2027_behavioral_mainline_protocol_20261122.md)
  with contract [`behavioral_mainline_contract_20261122.json`](./behavioral_mainline_contract_20261122.json)
- Mechanism plan (conditional supplementary analysis only):
  [`../docs/research/acl2027_error_complete_mechanistic_plan_20261119.md`](../docs/research/acl2027_error_complete_mechanistic_plan_20261119.md)
- Recent literature and transfer boundaries:
  [`../docs/research/acl2027_recent_literature_202608_11.md`](../docs/research/acl2027_recent_literature_202608_11.md)
- Machine-readable evidence registry:
  [`evidence_status_20261119.json`](./evidence_status_20261119.json)
- Workspace validity audit:
  [`VALIDITY_AUDIT_20261119.md`](./VALIDITY_AUDIT_20261119.md)
- Current oral/best-paper asset audit:
  [`../docs/research/coling2027/coling2027_oral_best_paper_asset_readiness_joint_v2_20261120.md`](../docs/research/coling2027/coling2027_oral_best_paper_asset_readiness_joint_v2_20261120.md)
- External benchmark registry (released annotations first):
  [`external_benchmark_registry_20261121.json`](./external_benchmark_registry_20261121.json)
- External snapshot audit (read-only):
  [`../results/acl2027/external_benchmark_snapshot_audit_20261121.json`](../results/acl2027/external_benchmark_snapshot_audit_20261121.json)

`EXECUTION_STATUS.md` and `PROGRESS.md` are retained as explicitly superseded
historical reports. Their mock-derived Qwen/Llama numbers are not evidence.

## Current verified state (2026-11-20)

| Asset | Status | Claim boundary |
|---|---|---|
| Four-model controlled candidate-set landscape | Active joint-boundary v2 | Pairwise-to-full-set gaps are model-conditional; no internal mechanism claim. |
| Four-model generation bridge | Active joint-v2, cross-model gate failed | Interface-conditional behavioral boundary; not a general generation predictor. |
| Native-neuron ablation smoke | Code corrected; GPU replay pending | Historical runs used a query-plus-continuation window and are superseded. |
| Paired patching smoke | Self-patch identity control implemented; GPU replay pending | Historical run predates the required identity/no-op gate. |
| FANToM/OpenToM candidate audit | Awaiting genuine two-annotator plus adjudicator labels | No natural-benchmark claim or model scoring before that gate. |
| Fu–Zheng language/ICL transfer | Inference-only design block | Representation, description, demonstrations, and position are prompt interventions on frozen models. |

## Active empirical hierarchy

1. **Behavior:** reproduce exact pairwise and full-set winners under a joint
   prompt–candidate tokenization contract.
2. **Prediction:** predict the exact wrong winner on held-out worlds and a
   disjoint representation family.
3. **Causality:** compare native neurons, communities, learned features, and
   residual subspaces against norm-matched random controls, self-patch
   identity, continuation-only, and mismatched-world controls.
4. **Structural transfer:** test language representation, task description,
   demonstration structure, and evidence position with checkpoint weights
   frozen.
5. **External validity:** reuse released benchmark labels and splits first;
   unlock provenance scoring only after genuine human candidate validation.

## Historical implementation branches

`task2_spectral/`, `task3_ltheory/`, and `shared_data/` contain mock-derived or
hand-parameterized fixtures. They may be used for serialization tests only and
must never be cited as empirical activation, hierarchy, spectral, or model
comparison results.
