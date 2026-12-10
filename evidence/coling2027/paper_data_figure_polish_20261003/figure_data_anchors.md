# Figure data anchors

## Measurement-gap robustness

Source: `results/coling2027/internal_main_displays_20261001/measurement_gap_robustness_data.csv`.

- Metric: hidden wrong-source rate among binary-correct, typed-wrong responses.
- Uncertainty: 95% bootstrap confidence intervals over worlds.
- Exact label balance: Qwen2.5-7B 8.92% [7.88, 10.01]; Llama-3.2-3B 26.88% [25.24, 28.46].
- Query-aligned instruction: Qwen2.5-7B 7.14% [6.26, 8.05]; Llama-3.2-3B 25.94% [23.87, 28.00].
- Complete two-token sequence: Qwen2.5-7B 12.36% [7.64, 17.22]; Llama-3.2-3B 24.31% [15.14, 33.61]; DeepSeek-R1-Distill-Qwen-7B 13.06% [7.92, 20.14]; Qwen2.5-3B 17.08% [7.22, 29.31]; Mistral vocab A 2.78% [0.83, 5.42]; Mistral vocab B 10.56% [5.00, 17.22].
- Evidence tier: final named-checkpoint/profile replication; not population-level family generality.

## Complete-sequence topology boundary

Source: `results/coling2027/internal_main_displays_20261001/complete_sequence_topology_boundary_data.csv`.

- Metric: topology interaction Gamma under complete equal-length two-token sequence scoring.
- Uncertainty: 95% bootstrap confidence intervals over worlds.
- Profile order: Qwen2.5-7B, Qwen2.5-3B, Llama-3.2-3B, DeepSeek-R1-Distill-Qwen-7B, Mistral vocab A, Mistral vocab B.
- Description order: positive nonzero for Qwen2.5-7B, Qwen2.5-3B, DeepSeek, and Mistral vocab B; intervals include zero for Llama and Mistral vocab A.
- Reference form: all six intervals include zero.
- Negation/evidence: positive nonzero for Qwen2.5-7B; intervals include zero for Qwen2.5-3B and Llama; negative nonzero for DeepSeek and both Mistral profiles.
- Evidence tier: final named-profile estimates; the within-Mistral change blocks vocabulary-invariant wording.

## Greedy-generation summary

Sources: `results/coling2027/stage77_greedy_generation_20261001/mapping_and_agreement.csv` and `results/coling2027/stage77_greedy_generation_20261001/generation_topology.csv`.

- Strict mapping: 100.00% [100.00, 100.00], frozen gate 95%.
- Sequence agreement: 72.22% [66.53, 78.19], frozen gate 50%.
- Description order topology: +20.00 pp [7.50, 35.00], interval excludes zero.
- Reference-form topology: +11.25 pp [-1.25, 26.25], interval includes zero.
- Negation/evidence topology: 0.00 pp [0.00, 0.00], frozen predicted-positive test unresolved.
- Uncertainty: 95% intervals from resampling 20 crossed worlds.
- Evidence tier: constrained greedy location-only generation, not naturalistic free-form transfer or an internal causal mechanism.
