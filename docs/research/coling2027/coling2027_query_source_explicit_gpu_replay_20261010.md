# GPU paired replay of the explicit queried-belief interface (2026-10-10)

This replay keeps the 720 query-aligned Qwen score rows and model checkpoint
fixed. It changes only the generation suffix to:

> Answer only the queried character's believed location. Do not answer the
> actual location or another character's belief.

The run completed on the RTX 5060 Ti through PyTorch CUDA. NVML still reports a
595.99 userspace versus 595.84 kernel mismatch, but CUDA inference completed
and all 720 rows were generated.

## Paired result on complete-sequence score labels

The frozen interface has risk difference `+5.67 pp` (95% CI crosses zero). The
explicit-target interface gives:

- mapping: `698/720 = 96.94%`;
- audit risk difference: `+36.77 pp`, 95% world-bootstrap CI `[+19.15,
  +50.92]`;
- high-margin risk difference: `+10.57 pp`, 95% CI `[+6.06, +15.79]`;
- output bridge gate: **PASS** under the existing descriptive gate.

The paired source transitions include 72 `reality -> queried_belief`
changes. This is a real interface intervention effect, not a parser-only
change.

## Trade-off by topology

The intervention reduces object-decoy reality overrides from 75 to 28 among
pairwise-correct rows (plus 2 unmapped). However, it introduces new
other-agent/unmapped outcomes in the controls:

- role-decoy: 3 other-agent errors and 13 unmapped rows, versus zero errors and
  zero unmapped under frozen wording;
- role-object-decoy: 26 other-agent errors and 2 unmapped, versus 6 errors and
  zero unmapped under frozen wording.

Thus the negative result is genuinely repairable for object-decoy, but the
current explicit suffix is not a universally safe repair. It trades a
reality-dominated object failure for source-specific control failures. The
scientifically supported claim is therefore **model-, topology-, and
interface-conditional repair**, not a universal generation law.

Machine-readable assets:

- `results/coling2027/fresh_bridge_replication_20261009/qwen_query_source_explicit_complete_bridge_analysis.json`
- `results/coling2027/fresh_bridge_replication_20261009/qwen_query_source_explicit_complete_topology_diagnosis.json`
- `results/coling2027/fresh_bridge_replication_20261009/qwen_query_source_explicit_complete_interface_diagnosis.json`

