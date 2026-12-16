# Stage 65: Llama-3.2-3B cross-family typed-topology protocol

Date frozen: 2026-09-30

## Question

Does the description-order topology effect observed in the tested Qwen
checkpoints transport to one non-Qwen checkpoint when prompt text, candidate
answers, item identities, and the behavioral estimand are held fixed?

## Checkpoints and frozen inputs

- New checkpoint: `LLM-Research/Llama-3.2-3B-Instruct` from the public
  ModelScope mirror, revision
  `e443548a5da3c59ed14484f4bf4a3c61cccd7cab`.
- Scale-matched comparison: `Qwen2.5-3B-Instruct`, using the completed Stage 62
  scores on the same prompts.
- Frozen manifest:
  `results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl`.
- Frozen manifest SHA-256:
  `7ce442b05ecdc2a169932943d2ffb94ec61c3e3975329f66e82c15db7ce1c8ea`.
- Expected design: 2,640 rows, 240 parent groups, 40 item-disjoint worlds,
  three pressure topologies, two context-length blocks, and the unchanged
  linguistic variants.

The tokenizer preflight must show 2,640 unique IDs, zero non-single-token typed
candidates, and all prompts within the checkpoint context window. The observed
Llama tokenizer lengths are 1,019--1,024 tokens in the nominal 1,024 block and
2,043--2,048 in the nominal 2,048 block. These are close but are not described
as exact cross-tokenizer length equality.

## Estimand

For every arm, the behavioral binding margin is:

> query-specified queried-belief log probability minus the strongest typed
> competitor

where the typed competitors are reality, other-agent belief, and the object
distractor. For each linguistic axis, the topology estimand is the joint
role+object pressure effect minus the mean of the two single-pressure effects,
aggregated within world across the two length blocks.

## Frozen claim roles and gates

### Confirmatory primary axis

`description_order = state_first - role_first`, predicted positive.

The Llama cross-family transport gate passes only if all conditions hold:

1. the world-cluster bootstrap 95% CI is strictly above zero;
2. the mean effect is positive in both length blocks; and
3. the one-sided world-level sign-flip test has `p <= .05`.

There is one confirmatory primary axis, so no multiplicity correction is
required for this gate.

### Boundary diagnostics

`coreference_pronoun_ambiguity` and `negation_evidential_wording` are frozen as
boundary diagnostics. Their point estimates, world-bootstrap intervals,
length-block means, and two-sided sign-flip p-values will be reported regardless
of direction. They cannot promote or demote the primary description-order gate.

### Scale-matched paired contrast

For every axis, compute the paired world-level difference
`Gamma_Llama3.2-3B - Gamma_Qwen2.5-3B` on identical prompt hashes. These
contrasts are descriptive architecture/checkpoint comparisons, not causal
architecture effects.

## Completion and interpretation boundary

Completion requires the expected row/parent/world counts, exact stimulus-ID and
prompt-hash alignment with Stage 62, finite typed scores, single-token typed
candidates, the passed tokenizer preflight, and the existing item-disjoint
source decision.

If the primary gate passes, the allowed claim is limited: description-order
transport is observed in this one Llama checkpoint under the frozen answer
interface. This does not establish universal model-family generality. Whether
the gate passes or fails, the experiment cannot support causal architecture or
instruction-tuning attribution, internal mechanism claims, human ToM claims, or
natural-language prevalence claims.

This is an internal research protocol. It does not modify the manuscript or a
submission package.
