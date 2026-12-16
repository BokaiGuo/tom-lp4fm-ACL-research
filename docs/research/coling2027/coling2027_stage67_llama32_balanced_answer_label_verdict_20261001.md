# Stage 67: Llama-3.2-3B Exact Balanced-Label Verdict

## Outcome

Stage 67 validates the prespecified measurement gate in
Llama-3.2-3B-Instruct. Across 11,520 scored prompts and 40 independent worlds,
26.88% of rows are binary-correct but typed-wrong. The world-bootstrap 95%
interval is [25.24%, 28.46%], whose lower bound is above zero.

The score file contains exactly 11,520 unique rows. Score IDs and prompt hashes
align with the unchanged Stage 66 manifest. Within every frozen source prompt,
each typed role receives each of the eight answer labels exactly once, and all
eight labels are single-token under the Llama tokenizer.

## Topology boundary

| Axis | Mean topology effect | 95% world-bootstrap interval | Holm-adjusted p | Prespecified result |
|---|---:|---:|---:|---|
| Description order | -0.228 | [-0.375, -0.081] | 1.000 | Fail; opposite overall sign and length-unstable |
| Reference form | -0.250 | [-0.495, -0.010] | 0.082 | Diagnostic only; length-unstable |
| Negation/evidence | -0.407 | [-0.614, -0.194] | 1.000 | Fail; opposite sign and length-unstable |

Thus the measurement result transports to this named Llama checkpoint under
exact label balance, while the Qwen2.5-7B-Instruct description-order and
negation/evidence topology does not. This distinction is scientifically useful:
typed source identifiability failure is the more robust object; the detailed
language-form geometry is checkpoint/family-specific.

## Cross-checkpoint comparison

The exact same 11,520 prompts give positive hidden wrong-source lower bounds in
both named checkpoints:

- Qwen2.5-7B-Instruct: 8.92%, 95% CI [7.88%, 10.01%].
- Llama-3.2-3B-Instruct: 26.88%, 95% CI [25.24%, 28.46%].

These rates are descriptive under the shared protocol; Stage 67 did not
prespecify a paired test of their difference.

## Evidence integrity

- Complete score rows: 11,520/11,520.
- Independent worlds: 40.
- Parent-by-rotation groups: 1,920.
- Exact global and per-source role-token balance: passed.
- Full Stage 67 audit and the Qwen--Llama comparison were each rebuilt twice;
  every CSV, JSON, PDF, PNG, and SVG was byte-stable.
- All standalone figures were visually inspected and have complete labels with
  no legend/data collision.

## Claim boundary

Allowed: exact-balanced-label replication of the behavioral measurement gap in
the named Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct checkpoints, together
with a direct Llama boundary for the Qwen topology effects.

Not allowed: arbitrary-vocabulary invariance, universal model-family
generality, internal causal source selection, or human-like theory of mind.

This is an internal research verdict. No manuscript or submission package was
modified.
