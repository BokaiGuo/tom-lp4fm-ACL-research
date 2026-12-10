# Annotator B E1 agent draft

This directory contains an **independent AI-agent preannotation draft**, not a
genuine human annotation sheet. It is intended only for the user's later manual
review. It must not open the E1 gate, contribute to human agreement statistics,
or authorize model scoring.

## Inputs and protocol

- FANToM and OpenToM constructor sheets under
  `runs/coling2027_natural_candidate_audit_20261008/`.
- The repository construction protocols and blinded-validation schema.
- No model scores and no other annotator output were read.

The draft preserves item IDs, full original contexts/questions, and original
belief/reality candidates. For eligible OpenToM items it records the exact new
sentence, insertion point, full intervened context, source and generic candidate
texts, evidence/rationale, provenance labels, 1--5 plausibility ratings,
insertion validity, and source/generic matching. Uncertain or invalid items are
excluded rather than repaired silently.

## Coverage and difficult cases

Fourteen of 580 pending rows were reviewed: six FANToM and eight OpenToM. Five
OpenToM rows received candidate drafts; eight rows were excluded and one was
marked uncertain. The remaining 566 rows are explicitly unreviewed.

The FANToM sample repeatedly supplied only the queried lack-of-access meaning
and the factual answer; neighboring reservoir answers often answered a different
question. OpenToM items 173, 216, and 259 exposed narrative/access conflicts and
were excluded or marked uncertain. These are priority cases for human review.
