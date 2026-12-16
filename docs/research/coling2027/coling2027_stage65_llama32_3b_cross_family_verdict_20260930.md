# Stage 65: Llama-3.2-3B cross-family verdict

Date: 2026-09-30

Decision: `stage65_llama32_3b_cross_family_description_transport_not_validated`

Measurement decision: `stage65_llama32_binary_accuracy_gap_validated`

## Completed evidence

The frozen Stage 58 manifest was scored on
`LLM-Research/Llama-3.2-3B-Instruct` revision
`e443548a5da3c59ed14484f4bf4a3c61cccd7cab` without changing prompts,
candidate answers, item identities, linguistic variants, or the behavioral
estimand. The run contains 2,640 finite score rows, 240 complete parent groups,
and 40 item-disjoint worlds. Stimulus IDs and prompt hashes align exactly with
the Qwen2.5-3B-Instruct Stage 62 scores. All four typed candidates are single
token under the Llama tokenizer.

The estimand remains query-specified queried-belief log probability minus the
strongest typed competitor.

## Frozen primary result

The sole confirmatory cross-family axis was description order. It did not pass:

- overall topology effect: `Gamma = -0.0895`, world-bootstrap 95% CI
  `[-0.4481, 0.2686]`;
- nominal 1,024-token block: `+0.1190`;
- nominal 2,048-token block: `-0.2980`;
- one-sided world sign-flip `p = .6818`.

The interval crosses zero and the two length blocks have opposite directions.
The result therefore contradicts a cross-family description-order transport
claim. The positive description-order effect remains supported only within the
tested Qwen Instruct checkpoints.

## Frozen boundary diagnostics

- Reference form: `Gamma = -0.1733`, CI `[-0.4697, 0.1583]`, with opposite
  length-block directions (`+0.5042`, `-0.8508`). This is not a stable effect.
- Negation/evidential wording: `Gamma = -0.5220`, CI
  `[-0.7915, -0.2331]`, with both length blocks negative (`-0.9227`,
  `-0.1214`) and two-sided sign-flip `p = .00085`. This diagnostic is a
  direction-reversed checkpoint/family boundary, not evidence for a universal
  negative effect.

## Scale-matched paired comparison

On identical prompts, Llama-3.2-3B minus Qwen2.5-3B topology differences were:

- description order: `-2.4791`, CI `[-3.1890, -1.7752]`;
- reference form: `-0.2317`, CI `[-0.6148, 0.1702]`;
- negation/evidential wording: `-0.5849`, CI `[-0.9226, -0.2258]`.

These are descriptive matched-prompt checkpoint contrasts. They do not identify
a causal architecture or training effect.

## Accuracy/source-identifiability result

The measurement claim did transport to Llama:

- binary belief-versus-reality accuracy: `62.27%`;
- typed source correctness: `34.43%`;
- hidden wrong-source capture: `27.84%`, world-bootstrap CI
  `[22.01%, 33.71%]`;
- tie-excluded hidden-capture CI: `[22.08%, 34.04%]`;
- hidden capture conditional on binary correctness: `44.71%`;
- hidden winners: 732 other-agent, 2 object-distractor, and 1 tied row.

Thus binary accuracy conceals a strictly positive typed wrong-source gap in the
tested Llama checkpoint, extending the measurement result beyond the Qwen
lineage.

## Claim update

Allowed:

1. Binary accuracy can conceal typed wrong-source capture in the tested Qwen
   and Llama checkpoints under this forced-choice answer interface.
2. Description order transports across the tested Qwen Instruct checkpoints
   but not to Llama-3.2-3B-Instruct under identical prompts.
3. Linguistic topology effects are axis- and checkpoint/family-specific.

Forbidden:

- universal model-family generality;
- a causal architecture or instruction-tuning effect;
- internal causal source selection or a belief-binding circuit;
- human ToM or natural-language prevalence claims.

This is an internal research verdict. No manuscript source or submission
package was modified.
