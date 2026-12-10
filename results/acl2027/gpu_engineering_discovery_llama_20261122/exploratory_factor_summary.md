# Llama discovery exploratory factor summary

This is a claim-ineligible, discovery-only 120-world/960-row real-GPU smoke
under the current hash-consistent ACL2027 contract.

## Integrity

- Checkpoint: Llama-3.2-3B-Instruct, revision `e443548a5da3c59ed14484f4bf4a3c61cccd7cab`.
- Runtime: RTX 5060 Ti, CUDA 12.8, bf16, zero optimizer steps.
- All 960 joint boundaries and query positions verified.

## Factor profile

| factor | rows | pairwise P | full-set F | hidden H |
|---|---:|---:|---:|---:|
| topology=object | 240 | .825 | .704 | 29 |
| topology=other-agent | 240 | .858 | .683 | 42 |
| topology=other-agent+object | 240 | .887 | .633 | 61 |
| topology=reality-only | 240 | .692 | .567 | 30 |
| description=rival-first | 480 | .752 | .623 | 62 |
| description=target-first | 480 | .879 | .671 | 100 |
| evidence=explicit-nonaccess | 480 | .821 | .675 | 70 |
| evidence=implicit-event-hiding | 480 | .810 | .619 | 92 |
| provenance=matched-generic | 480 | .856 | .679 | 85 |
| provenance=source-bearing | 480 | .775 | .615 | 77 |
| query=relevant | 480 | .835 | .617 | 105 |
| query=irrelevant | 480 | .796 | .677 | 57 |
| assertion=direct | 480 | .794 | .617 | 85 |
| assertion=reportative | 480 | .838 | .677 | 77 |
| task=minimal | 480 | .762 | .558 | 98 |
| task=source-complete | 480 | .869 | .735 | 64 |

The same task-description factor that dominated Qwen remains directionally
important for Llama, although the magnitude is smaller. This cross-model
replication supports treating task-description completeness as an explicit
stratum and potential code/interface confound before interpreting pooled
negative results.
