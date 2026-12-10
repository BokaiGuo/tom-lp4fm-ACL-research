# Provenance score-decomposition verdict

Date: 2026-10-08
Decision: `observable_score_decomposition_only`

## Result

The matched other-agent-minus-generic contrast changes the normalized
focal-minus-queried-belief margin in opposite directions:

| Checkpoint | Focal shift | Belief-suppression component | Margin shift |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | +1.70 [1.34, 2.07] | +0.23 [0.16, 0.31] | +1.93 [1.53, 2.35] |
| Llama-3.2-3B-Instruct | -0.86 [-0.95, -0.77] | -0.27 [-0.33, -0.20] | -1.13 [-1.27, -0.99] |

Values are log-probability units after within-row log normalization over the
four candidates. Intervals use 20,000 world-bootstrap resamples over 120 worlds.
The exact decomposition is margin shift = focal shift + belief-suppression
component.

The hash-stratified 36-world confirmation subset preserves the directions:

- Qwen focal +1.63 [0.99, 2.29], belief suppression +0.28 [0.13, 0.45],
  margin +1.91 [1.19, 2.66].
- Llama focal -0.78 [-0.96, -0.60], belief suppression -0.25
  [-0.39, -0.12], margin -1.03 [-1.32, -0.75].

The paired Qwen-minus-Llama interaction is +2.57 [2.18, 2.96] for focal shift,
+0.50 [0.41, 0.59] for belief suppression, and +3.06 [2.63, 3.52] for the
focal-minus-belief margin.

## Interpretation

The sign reversal is carried primarily by opposite focal-candidate movement,
with queried-belief movement reinforcing the difference. Qwen assigns the focal
candidate more relative score and queried belief less when the focal mention is
another agent's belief; Llama does the reverse. This is a behavioral localization
of the score contrast, not an explanation in terms of representations,
attention, architecture, or causal routing.

Because the discovery/confirmation split was frozen after the top-1 sign
reversal was already known, it confirms the decomposition but is not an
independent replication of the reversal. The next confirmatory experiment must
use new event schemas and new lexical sets.

## Frozen prediction for the next experiment

Under a matched other-agent-versus-generic provenance intervention on new
schemas and lexical sets:

1. Qwen's focal-minus-belief margin will increase; both focal promotion and
   queried-belief suppression will have positive components.
2. Llama's focal-minus-belief margin will decrease; focal score will fall and
   queried-belief score will rise.
3. The paired Qwen-minus-Llama interaction will be positive for the focal,
   belief-suppression, and total margin components.

Failure of any directional prediction blocks an explanatory provenance claim
and leaves the paper at the candidate-set audit level.

## Evidence

- Frozen protocol:
  `docs/research/coling2027_provenance_score_decomposition_protocol_20261008.md`
- Analysis code: `scripts/analyze_provenance_score_decomposition.py`
- Machine-readable result:
  `results/coling2027/provenance_score_decomposition_20261008/decomposition_decision.json`

## Claim boundary

Allowed: observable score carrier; named-checkpoint behavioral prediction.
Forbidden: internal mechanism, architecture explanation, model-family law,
natural-benchmark transfer, or open-generation prediction.
