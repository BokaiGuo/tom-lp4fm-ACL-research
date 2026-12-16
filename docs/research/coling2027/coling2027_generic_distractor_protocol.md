# Prospective generic-distractor discriminator protocol

Date frozen: 2026-10-08, before any model scores were produced.

## Question

Does the same plausible candidate gain excess top-1 capture when it denotes
another character's belief rather than an irrelevant object's location or a
generic mentioned location? This separates source-provenance sensitivity from
the mechanically non-negative gap between pairwise and larger candidate sets.

## Frozen design

The manifest contains 120 independent worlds: 40 narrative, 40 event-log, and
40 indirect-report worlds. Every world is crossed with:

- three provenance assignments for one focal candidate: `other_agent`,
  `irrelevant_object`, and `generic_mention`;
- four lexical/answer-position rotations; and
- two surface realizations.

This yields 2,880 rows per model. Within every matched block, the four candidate
strings are identical across provenance conditions. All candidates are distinct,
occur exactly twice, and contain exactly two tokens under both frozen Qwen and
Llama tokenizers. The focal candidate's final token distance to the question is
identical across provenance conditions. Role-to-string and option-position
rotations balance lexical identity and recency.

Manifest:
`runs/coling2027_generic_distractor_20261008/manifest.jsonl`

Frozen SHA-256:
`57d44d193df95d639f99611277a72ddeab5358cfec5dd36ab65e84842f0df546`

The 120 world-state signatures are unique and have zero exact overlap with the
frozen Stage69 pool. This is a new prospective control pool, not a reanalysis of
the earlier 40 worlds.

## Models and scoring

1. Qwen2.5-7B-Instruct local snapshot, 8-bit (`partial`).
2. Llama-3.2-3B-Instruct local checkpoint, float16 (`final` for the named
   checkpoint and protocol).

Score complete two-token candidate sequences by summed autoregressive log
probability. Do not tune prompts, candidate phrases, rotations, or thresholds
after inspecting either model.

## Estimands

Primary:

```text
excess source capture
  = P(focal candidate is four-way winner | other-agent provenance)
  - P(focal candidate is four-way winner | generic provenance)
```

Secondary:

- other-agent minus irrelevant-object focal capture;
- the same contrasts conditional on belief beating reality;
- joint binary-correct and four-way-wrong incidence;
- focal-minus-belief margin contrasts;
- results by template family and surface realization.

All intervals use 20,000 percentile-bootstrap resamples of the 120 worlds.
Rows, rotations, conditions, and surfaces are carried together within each
resampled world.

## Frozen promotion gate

Source-specific excess capture is promoted only if, for both named models:

1. the lower 95% bound of other-agent minus generic focal capture exceeds five
   percentage points;
2. both surface realizations have positive point estimates;
3. all three template families have positive point estimates;
4. every leave-one-world-out estimate remains positive; and
5. every candidate-set stratum has a positive point estimate.

If the gate fails, retain only a general pairwise-versus-top-1 evaluation blind
spot and stop adding checkpoints to rescue a portable source-specific claim.

## Claim boundary

Even a pass is behavioral evidence for two named checkpoints on controlled
synthetic stories. It does not identify an internal source representation,
causal routing, human-like ToM, or unrestricted model-family generality. The
manuscript and submission package remain unchanged until this and the matched
interface bridge are resolved.
