# FANToM natural candidate construction protocol

This is a candidate-authoring stage, not a model evaluation and not the blinded
validation stage. Work from the conversation and evidence, never from model
scores or the desired experimental direction.

For each row:

1. Mark the item eligible only if four distinct answers can answer the original
   belief question in the same grammatical form: queried-agent belief, reality,
   another semantically licensed information source, and a generic plausible
   distractor.
2. The official wrong answer is only a suggestion for reality. Copy or revise it
   only when the context supports it, and quote the supporting context.
3. The other-source candidate must be licensed by a named speaker, record, or
   reported belief in the context and must differ in meaning from reality.
4. The generic candidate must be locally plausible and answer-compatible but
   must not encode a character's belief or the actual state. Explain why it is
   plausible; do not use an arbitrary unrelated answer.
5. Mark ineligible rather than inventing a distinction the conversation does
   not contain. Ineligibility is a valid and expected outcome.
6. Do not normalize length or wording to favor any model. Token/length matching
   is applied only after semantic construction and before blinded validation.

After this sheet is frozen, a separate script randomizes candidate order and
creates role-blinded validation sheets for at least two independent human
annotators. The constructor must not serve as either primary validator.
