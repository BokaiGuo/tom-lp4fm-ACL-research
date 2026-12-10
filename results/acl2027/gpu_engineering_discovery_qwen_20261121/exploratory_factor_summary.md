# Qwen discovery exploratory factor summary

This report summarizes the 120-world, 960-row real-GPU engineering smoke under
the hash-consistent ACL2027 execution contract. It is deliberately
claim-ineligible (`real_data_exploratory_smoke`) and does not unlock any gate.

## Integrity

- Checkpoint: Qwen2.5-7B-Instruct, revision `a09a35458c702b33eeacc393d103063234e8bc28`.
- Runtime: RTX 5060 Ti, CUDA 12.8, bf16, zero optimizer steps.
- Rows: 960 across 120 discovery worlds and 30 atomic chunks.
- Prompt/candidate checks: all 960 joint boundaries and query positions verified;
  all rows have equal candidate token counts.
- Pre/post checkpoint fingerprints match.

## Factor profile

| factor | rows | pairwise P | full-set F | hidden H | winner counts (belief/reality/other/object) |
|---|---:|---:|---:|---:|---|
| topology=object | 240 | .679 | .629 | 12 | 151 / 64 / 13 / 12 |
| topology=other-agent | 240 | .654 | .604 | 12 | 145 / 69 / 26 / 0 |
| topology=other-agent+object | 240 | .717 | .642 | 18 | 154 / 51 / 23 / 12 |
| topology=reality-only | 240 | .629 | .592 | 9 | 142 / 87 / 11 / 0 |
| description=rival-first | 480 | .713 | .667 | 22 | 320 / 128 / 21 / 11 |
| description=target-first | 480 | .627 | .567 | 29 | 272 / 143 / 52 / 13 |
| evidence=explicit-nonaccess | 480 | .742 | .671 | 34 | 322 / 112 / 34 / 12 |
| evidence=implicit-event-hiding | 480 | .598 | .562 | 17 | 270 / 159 / 39 / 12 |
| provenance=matched-generic | 480 | .706 | .654 | 25 | 314 / 122 / 28 / 16 |
| provenance=source-bearing | 480 | .633 | .579 | 26 | 278 / 149 / 45 / 8 |
| query=relevant | 480 | .675 | .592 | 40 | 284 / 127 / 64 / 5 |
| query=irrelevant | 480 | .665 | .642 | 11 | 308 / 144 / 9 / 19 |
| assertion=direct | 480 | .635 | .583 | 25 | 280 / 156 / 26 / 18 |
| assertion=reportative | 480 | .704 | .650 | 26 | 312 / 115 / 47 / 6 |
| task=minimal | 480 | .440 | .367 | 35 | 176 / 227 / 54 / 23 |
| task=source-complete | 480 | .900 | .867 | 16 | 416 / 44 / 19 / 1 |

## Diagnostic consequence

The largest observed engineering factor is task-description completeness: the
minimal/source-complete split changes pairwise and full-set behavior much more
than the provenance label alone. This is exactly the kind of interface-level
confound that can create an apparent negative result. It is not evidence for a
universal mechanism, because the run is exploratory and discovery-only. Before
any confirmatory execution, the task-description factor must remain explicit in
the frozen model and statistical specification rather than being pooled away.
