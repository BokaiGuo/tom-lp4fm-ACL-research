# Four-model discovery smoke: interaction audit

All entries below are real fixed-checkpoint GPU forward passes in
`engineering_smoke` mode. They are discovery-only and explicitly
`claim_eligible=false`; they do not unlock any scientific gate.

Each model covers 120 discovery worlds, 960 rows, and 30 atomic chunks. All
rows passed joint token-boundary and query-position checks, and all runs used
bf16 with zero parameter updates.

| model | task description | P | F | H rate |
|---|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | minimal | .440 | .367 | .073 |
| Qwen2.5-7B-Instruct | source-complete | .900 | .867 | .033 |
| Llama-3.2-3B-Instruct | minimal | .762 | .558 | .204 |
| Llama-3.2-3B-Instruct | source-complete | .869 | .735 | .133 |
| Mistral-7B-Instruct-v0.3 | minimal | .817 | .723 | .094 |
| Mistral-7B-Instruct-v0.3 | source-complete | .767 | .694 | .073 |
| Phi-3.5-mini-instruct | minimal | .963 | .773 | .190 |
| Phi-3.5-mini-instruct | source-complete | .990 | .919 | .071 |

## Interpretation

Three models show lower hidden-failure prevalence under source-complete task
descriptions; Mistral shows the reverse P/F direction but still a modestly
lower H rate. The effect is therefore not a universal wording repair. It is a
model-dependent interaction between task-description realization and the
candidate-set decision. The confirmatory estimand must retain this factor and
its interaction with topology instead of pooling all eight rewrites into one
unqualified negative or positive claim.

## Code-level closure

The complete discovery runs also rule out the main implementation explanations
for the earlier negative results: no truncation, no unmapped rows, no unequal
candidate token lengths, no query-position mismatch, and no weight mutation
were observed in these runs. Mistral's earlier max-4 generation failure remains
a separate output-budget bug, already repaired only in a sensitivity replay.

## Formal-gate boundary

These runs diagnose the protocol and code path but cannot pass Gate A-F. A
claim-eligible result still requires the externally timestamped successor
contract, authorized discovery/validation/locked-test execution, and genuine
human validation for the natural-data gates.
