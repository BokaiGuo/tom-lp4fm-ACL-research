# Stage 66: balanced answer-label rotation protocol

Date frozen: 2026-09-30, before model scoring

## Question

Does the binary-correct/typed-wrong source-identifiability gap persist when
answer-token identity is exactly balanced across the four typed roles?

The prior leave-one-world-out additive audit found large answer-token effects
and an imbalanced token-by-role design. Stage 66 replaces that post-hoc model
with a direct intervention on the answer labels while preserving the frozen
Stage 58 task instances.

## Construction

- Start from the 40 independent Stage 58 worlds.
- Retain only the six arms in the three prespecified two-arm contrasts.
- For every retained prompt, apply all eight cyclic bijections over the fixed
  token set: `bin`, `case`, `closet`, `crate`, `locker`, `pouch`, `tray`, and
  `vase`.
- Rename locations consistently in the story, candidate mapping, typed answer
  fields, and event manifest.
- Do not change the description, neutral padding, event sequence, queried
  character, source identity, linguistic arm, topology, or target length.
- Require every candidate to remain one token and every prompt to retain its
  exact 1024- or 2048-token length.

This gives 11,520 rows: 40 worlds x 3 topology families x 2 lengths x 6 arms x
8 label rotations. Within every original prompt, each typed role is assigned
each answer token exactly once across the eight rotations.

## Frozen analyses

### Primary measurement gate

For each row, define binary correctness as queried-belief log probability
greater than reality log probability. Define typed correctness as queried-belief
log probability greater than all three typed competitors. The hidden
wrong-source indicator is binary correct and typed incorrect.

Average the indicator within each world across all topology, length, arm, and
rotation cells. Resample the 40 worlds with replacement. The primary gate passes
when the 95% world-bootstrap lower bound of the hidden wrong-source rate is
strictly greater than zero.

### Secondary topology diagnostic

Within each label rotation, compute the Stage 58 linguistic-arm difference in
binding margin, then compute joint topology minus the mean of the two single
topologies. Average the eight rotation-specific interactions within world and
length before inference. Report world-bootstrap intervals and paired sign-flip
tests for all three axes, with Holm correction across those three tests.
Description order and negation/evidential wording are directional robustness
checks; reference form remains diagnostic.

## Decision boundaries

Passing the primary gate permits: the binary-versus-typed measurement gap
persists under an exactly balanced cyclic answer-label intervention in the
tested Qwen2.5-7B-Instruct interface.

It does not permit: all lexical confounds are eliminated; answer labels are the
only surface-form factor; the rotation estimates a human psycholinguistic
effect; or the result generalizes to arbitrary vocabularies, tasks, or model
families.

No manuscript or submission package is part of this protocol.
