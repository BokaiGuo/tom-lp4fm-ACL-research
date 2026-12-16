# Stage-52 N0 audit: topology estimand correction (2026-11-22)

## Finding

The first exploratory N0 audit was not comparable to the frozen Stage-52
confirmation gate. It computed the 2x2 interaction using only `role_decoy`.
The frozen gate instead defines a topology contrast at each context length:

```text
joint - 0.5 * (role_decoy + object_decoy)
```

and then averages the 1024- and 2048-token contrasts before fitting the
construction interaction. Restricting the audit to one topology therefore
created a code-level estimand mismatch and could not be used to diagnose the
reported residual.

## Repair

`scripts/audit_stage52_n0_probability_rank.py` now reproduces the frozen
topology contrast exactly, while evaluating the same residual on four scales:
log-probability binding margin, normalized candidate probability margin, rank,
and full-set top-1. The corrected audit was rerun on the existing Qwen
Stage-52 CSV and written to:

`results/acl2027/stage52_n0_probability_rank_audit_topology_corrected_20261122.json`

The corrected post-hoc means are:

| predicate | score | probability | rank | top-1 |
|---|---:|---:|---:|---:|
| reportative | +0.225 | +0.225 | +0.225 | +0.225 |
| factive | +0.100 | +0.100 | +0.100 | +0.100 |

These values are descriptive only. The artifact remains `claim_eligible=false`
because it reuses an existing scored file and was not the preregistered fresh
confirmation split. It does, however, remove the earlier apparent negative
N0 result as evidence of a code-level topology mismatch.

## Boundary

This repair does not establish a scale-invariant composition law, does not
promote the neuron-gate branch, and does not replace the required fresh,
world-disjoint confirmation run. The correct next test is the frozen N0 run
with the topology contrast and uncertainty computed before inspecting its
direction.
