# New-schema provenance-factorial replication verdict

Decision date: 2026-10-08
Status: complete for the frozen manifest
Decision: **partial/factorial boundary; the Qwen-positive prediction was
falsified, while the Llama-negative direction replicated.**

## Frozen test

The preregistered test used 96 independent worlds, three new event schemas,
six new candidate vocabularies, two surfaces, and a fully crossed provenance ×
query-relevance × assertion-status design. The frozen primary cell was
query-relevant/direct assertion. Complete two-token continuations were scored
for 6,144 rows per checkpoint and uncertainty was computed by a 20,000-resample
world bootstrap.

The manifest was fixed before scoring:

- manifest SHA-256:
  `69c82b8a4c2d410456c2eac72ea39b9834282c5c95c3c283592edc381e2998ca`;
- Qwen score SHA-256:
  `bae7db27eca5241641ed73a1cbbe521d335f475c70bef84a505ad730a23ad8f0`;
- Llama score SHA-256:
  `67cec981373b41ee588fcc85ff2648d0db7f080683511ad6c5a0ab318f751ecd`.

The frozen prediction required positive focal shift, belief suppression, and
margin shift for Qwen2.5-7B-Instruct; negative values for all three quantities
for Llama-3.2-3B-Instruct; and positive Qwen-minus-Llama interactions.

## Primary result

| Checkpoint/contrast | Focal shift | Belief suppression | Margin shift |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | −3.454 [−4.039, −2.886] | −1.278 [−1.598, −0.978] | −4.732 [−5.495, −3.968] |
| Llama-3.2-3B-Instruct | −0.378 [−0.464, −0.295] | −0.201 [−0.232, −0.169] | −0.578 [−0.669, −0.490] |
| Qwen minus Llama | −3.077 [−3.663, −2.496] | −1.077 [−1.390, −0.789] | −4.154 [−4.944, −3.387] |

All intervals are 95% world-bootstrap intervals. Qwen failed all three frozen
directional checks and each estimate was resolved on the opposite side of
zero. Llama passed all three frozen directional checks. All three prospective
interactions also reversed.

## Robustness and interpretation

The Qwen primary margin shift was negative in every new schema: calendar
revision −5.783 [−6.452, −5.132], forwarding failure −7.899 [−9.068,
−6.881], and stale printed badge −0.514 [−0.875, −0.189]. It was also
negative for both surfaces, and every leave-one-world-out estimate remained
negative (range −4.791 to −4.597). This is not a noisy non-replication; it is a
resolved reversal of the frozen positive prediction.

Llama's primary margin shift remained negative in all three schemas, both
surfaces, and every leave-one-world-out estimate (range −0.587 to −0.567).
Accordingly, the named Llama checkpoint has the more stable negative behavioral
response in this stimulus family. The experiment does not identify an internal
mechanism or establish a model-family law.

The earlier Qwen-positive observation must therefore be described as
schema/wording-dependent. The data do not support a transportable
other-agent-provenance effect, and the model-dependent sign reversal did not
independently replicate on the frozen new structures and vocabulary.

## Consequence for the research program

This result closes the explanatory P3 branch under its preregistered stopping
rule. Do not change templates, add checkpoints, select cells, or modify prompts
to rescue the failed Qwen direction. Further model expansion is not warranted
for a universal provenance claim.

The failure does not weaken the candidate-set measurement question: whether
pairwise correctness hides full-set errors is logically and empirically
separate from the sign of any particular provenance perturbation. Research
effort therefore moves to P1 natural-benchmark consequence and P2 held-out
option-free prediction. The manuscript and submission package remain frozen
until those gates resolve.

Machine-readable decision:
`results/coling2027/provenance_factorial_replication_20261008/replication_decision.json`.
