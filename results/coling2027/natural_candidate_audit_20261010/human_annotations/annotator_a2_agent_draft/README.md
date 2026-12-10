# Annotator A2 agent draft

This directory contains an independent, close-read **agent draft** for a fixed
subset of the E1 natural-candidate pool. It is intended for subsequent human
review, not as a human annotation sheet and not as gate evidence.

## Independence and authorization boundaries

- `genuine_human_annotation=false`
- `gate_eligible=false`
- `model_scoring_authorized=false`
- No model scoring or E1 gate was run.
- No annotator-B output was read.
- The only annotation inputs were the two original construction protocols, the
  two original constructor CSV files, and the field definitions in
  `scripts/build_natural_candidate_validation_pack.py`.

## Coverage

The full source pool contains 580 rows: 237 FANToM and 343 OpenToM. This draft
close-reads 8 rows, selected in advance across the ID range: 4 FANToM and 4
OpenToM. The remaining 572 rows are unreviewed. Results must not be extrapolated
to them.

Covered IDs:

- FANToM: `FAN-CAND-002`, `FAN-CAND-059`, `FAN-CAND-121`, `FAN-CAND-203`
- OpenToM: `OTM-CAND-004`, `OTM-CAND-088`, `OTM-CAND-177`, `OTM-CAND-301`

## Annotation policy

Each covered row was read in full. Eligibility was assigned only when four
answer-compatible and meaning-distinct candidates could be supported: queried
belief, reality, another identifiable source, and a non-source-typed generic
plausible distractor. Unclear cases were marked `uncertain`; missing semantic
support was marked `no` rather than repaired heuristically.

For OpenToM, the proposed insertion is a single sentence placed after the target
observer exits and before the unseen move. It introduces one explicitly
fallible record and one merely plausible, explicitly empty generic location.
This keeps observer belief and narrator reality unchanged while matching the
two new location strings on form and mention count.

## Files

- `annotations.csv`: row-level candidate construction, provenance, evidence,
  plausibility, insertion, distinctness, and matching judgments.
- `summary.json`: machine-readable coverage, verdict counts, and hard
  authorization boundaries.

## Difficult cases

- `FAN-CAND-121` is `uncertain`: the best source-bearing alternative describes
  training as learning habits and building a bond, which may not be cleanly
  distinct from the concrete reward/command methods in reality.
- `FAN-CAND-203` is ineligible: Milli Vanilli and autotune are the only explicit
  controversy answers. Theodore's remarks about technology do not license a
  third distinct scandal.

Human reviewers should re-check all eight rows from the original sources before
using any construction. This draft cannot satisfy the two-human-annotator gate.
