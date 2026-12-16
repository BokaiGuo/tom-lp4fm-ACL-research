# Stage 70 Llama multi-token verdict

Date: 2026-10-01

Decision: `stage70_llama_complete_sequence_measurement_gap_replicated`

## Primary result

All 720 rows passed prompt identity, exact 1,024/2,048-token length, four-distinct-candidate, two-token-candidate, finite-score, model-identity, and complete-sequence checks across 20 independent worlds and 120 parent groups.

Llama full-sequence binary correctness is 67.50%, typed correctness is 43.19%, and the binary-correct/typed-wrong rate is 24.31% [15.14%, 33.61%]. The frozen primary gate passes.

On exactly matched rows, the single-token hidden rate is 28.75%. Full sequence minus single token is -4.44% [-13.06%, 4.72%], with a two-sided sign-flip p-value of 0.355. This does not establish equivalence, but it provides no detected directional interface shift.

## Topology diagnostic

| Axis | Full-sequence interaction | 95% world CI | Matched single-token interaction | 95% world CI |
|---|---:|---:|---:|---:|
| Description order | 0.097 | [-0.369, 0.534] | 0.071 | [-0.394, 0.531] |
| Reference form | -0.418 | [-1.073, 0.159] | -0.241 | [-0.579, 0.131] |
| Negation/evidence | 0.028 | [-0.340, 0.404] | -0.566 | [-0.990, -0.069] |

Every full-sequence topology interval includes zero. The measurement contribution therefore transfers across this answer-interface change, while the topology geometry does not support a corresponding invariance claim.

## Claim boundary

Allowed: Typed wrong-source capture remains positive under a fixed equal-length two-token complete-sequence interface in the named Llama-3.2-3B-Instruct checkpoint.

Boundary: All three full-sequence topology intervals include zero. Negation/evidence changes from a negative matched single-token interaction to a null full-sequence interaction; there is no cross-interface topology invariance claim.

Forbidden: arbitrary-vocabulary invariance, natural-language prevalence, model-family generality, a matched Llama Base/Instruct effect, or internal causal source selection.

This is an internal research verdict. No manuscript source or submission package was created, inspected, compiled, or modified.
