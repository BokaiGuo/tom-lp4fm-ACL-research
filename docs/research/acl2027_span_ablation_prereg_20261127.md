# Span-ablation design and predictions (fixed before any ablation is run)

**Date:** 2026-11-27
**Status:** pre-registered. No ablation has been executed. Evidence class will be
`real_data_exploratory_mechanistic_pilot`, not claim-eligible.
**Script:** `scripts/acl2027_span_ablation.py`

## Design

Population: rows where the model answers the direct belief question correctly and
then picks a different source on the full record (arbitration failures).

- Qwen2.5-7B: 1,589 rows on discovery
- Llama-3.2-3B: 849
- Mistral-7B: 514
- Phi-3.5-mini: 116

Sample: the first 20 failure rows per model (row order is deterministic).

Intervention: mean ablation at one decoder layer. For the token span of one source
sentence, its hidden states at layer L are replaced by the mean hidden state of the
remaining positions at that layer; everything else is unchanged. Applied one layer
at a time over all layers.

Sources ablated: `O` (other-agent sentence) and `D` (object sentence). Both name a
location that has no bearing on the queried agent's belief, which is why they are
the interesting ones.

Outcome per (row, source, layer): whether the model's answer for the belief question
becomes the queried belief (`restored`) or changes to another source (`changed`).

Verification: 5,520 of 5,520 source sentences were confirmed to appear verbatim in
their prompts, so span localisation does not depend on fuzzy matching. Spans that
still fail the tokenizer-boundary check are recorded as `span not found` and dropped.

## Predictions

**P-A1.** Ablating `O` or `D` at some layer restores the belief answer on more than
20% of sampled rows for Qwen. That is the claim that these sources are causally
responsible for the error, not merely correlated with it.

**P-A2.** The restore rate is low in the first quarter of layers (< 5%), rises in
the last quarter, and peaks within the final 25% of layers. That is the claim that
the bias is read out late rather than baked into the input representation.

**P-A3.** For Phi, whose arbitration-failure rate is 0.046, restoration is near zero
at every layer, because there is almost nothing to restore.

**P-A4.** Qwen's peak restore rate exceeds Llama's by at least 0.15, matching their
failure-rate gap.

## Falsifiers

- If restore rate is flat across layers (P-A2 fails), the error is not localisable
  to a layer band; the "late arbitration" story is wrong and must be dropped.
- If restore rate is near zero everywhere despite a 0.58 failure rate (P-A1 fails),
  the source sentences are not causally driving the answer at all, and the mention
  effects measured in the lattice are epiphenomenal. That would undercut the
  interpretation of the lattice result and must be reported as such.
- If ablating `O` and `D` restores the answer equally for Phi (P-A3 fails), the
  low-failure models are not structurally different in this respect.

## What this cannot show

Mean ablation is an intervention on a representation, not a circuit. It can localise
a layer band but cannot identify a component, and it does not distinguish "the model
reads the wrong source" from "the model uses the right source but the readout is
swamped". Reporting will be limited to layer-localisation language.
