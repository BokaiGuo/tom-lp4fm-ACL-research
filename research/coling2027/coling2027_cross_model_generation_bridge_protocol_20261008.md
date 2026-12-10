# Cross-model output-level generation bridge protocol

Date frozen: 2026-10-08, before Llama greedy generations were scored.

## Question

When complete-sequence scoring says the queried belief defeats reality, how
often does constrained greedy generation nevertheless emit another typed
candidate?  This directly tests whether the pairwise measurement blind spot is
visible at an output interface rather than only in candidate-score argmax.

## Frozen profiles

1. Qwen2.5-7B-Instruct source scores, 720 rows, SHA-256
   `79dd37c023c5ac051d86b1430ec14b8ee03d48c461ee26db0c1c95f485dafeb7`.
   The completed Stage 77 greedy outputs are reused.
2. Llama-3.2-3B-Instruct source scores, 720 rows, SHA-256
   `ae17da677aa5ad9b711fe9a0c3aa5ea92b793b8bc379812e0839453226176e37`.
   Greedy outputs will use the exact local Stage 65 checkpoint.

The two profiles share all 720 stimulus IDs and candidate maps.  Six hundred
plain prompts are byte-identical; 120 differ only in tokenizer-specific neutral
padding used to meet the frozen context-length construction.  The comparison is
therefore profile-matched, not a byte-identical-prompt model comparison.

## Generation interface

- Replace the final bare `Answer:` with `Give only the location. Do not
  explain.\nAnswer:`.
- Greedy decoding, one beam, no sampling, at most four new tokens.
- Map only an exact complete candidate phrase on the first non-empty generated
  line.  Zero matches are unmapped; multiple matches are ambiguous.

## Estimands

For each profile report:

1. strict mapping coverage;
2. `P(generated source != queried belief | sequence belief > reality)`;
3. the same quantity when the belief-over-reality odds exceed 1.5;
4. joint incidence over all rows;
5. decomposition into reality, other-agent, and object-distractor outputs;
6. agreement between generated source and complete-sequence four-way argmax.

Intervals use 20,000 bootstrap resamples of the 20 crossed worlds.

## Frozen gate

Output-level hidden capture is replicated across the two named profiles only if
for both models:

- mapping coverage is at least 95%;
- the lower 95% bound of generated wrong-source output conditional on binary
  sequence correctness exceeds 5%; and
- the corresponding high-margin lower bound exceeds 5%.

Failure in either model limits the claim to the passing named profile.  This
constrained location generation does not establish naturalistic dialogue
behavior or an internal source mechanism.
