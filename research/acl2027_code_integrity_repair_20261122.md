# ACL-2027 code/provenance integrity repair (2026-11-22)

## Scope

This repair targets execution failures that occurred before scientific
evaluation: historical pytest collection, stale frozen-contract hashes, and a
non-comparable Stage-52 N0 audit estimand. It does not alter model weights,
training, prompts, or claim-eligibility rules.

## Repairs completed

1. `pytest.ini` now limits the active suite to `tests/` and excludes archived
   historical trees, so duplicate module names cannot prevent collection.
2. The six active contracts now point to the observed hash of the frozen
   inference-only design contract; its authoritative evidence registry hash
   was also refreshed from the checked-in registry file.
3. The discovery diagnostic contract now points to the observed scorer-contract
   hash. All dependent input hashes were verified by the active validators.
4. `audit_stage52_n0_probability_rank.py` now uses the frozen Stage-52 topology
   contrast rather than the earlier role-only shortcut. The corrected audit is
   recorded separately and remains exploratory.

## Verification

```text
532 passed, 2 skipped, 2 warnings
```

The GPU engineering run also completed without OOM:

`results/acl2027/gpu_engineering_discovery_qwen_20261122/`

It produced 960 scored rows and 56 activation arrays on Qwen2.5-7B-Instruct
(`bfloat16`, no parameter updates), but is explicitly
`real_data_exploratory_smoke` and `claim_eligible=false`.

## Scientific boundary

The repairs remove code/provenance blockers and correct one false negative
diagnostic. They do not constitute a Gate-A/B/C/D/F pass. The current gate
completion audit remains `incomplete` because claim-eligible activation and
intervention runs, a fresh external freeze, and genuine human natural-data
validation are still absent.
