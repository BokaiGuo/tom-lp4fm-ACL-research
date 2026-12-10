# Remaining query-aligned negative-result diagnosis

Research-asset record only.  The manuscript and frozen preregistration remain
unchanged.

## New decomposition

The complete-sequence Qwen query-aligned bridge was decomposed by provenance
topology while keeping the score-defined hidden-failure label fixed.

| topology | pairwise-correct | hidden failures | generated errors | emitted error source | risk difference |
| --- | ---: | ---: | ---: | --- | ---: |
| object decoy | 90 | 8 | 75 | reality: 75/75 | +18.29 pp |
| role decoy | 231 | 14 | 0 | none | 0.00 pp |
| role + object decoy | 181 | 25 | 6 | other-agent: 4; reality: 2 | +5.44 pp |

The object-decoy cell is not a parser or truncation failure: every output maps
uniquely, and every error is a mapped reality answer.  More importantly, the
object-decoy errors occur even when the full-set score says the queried belief
is the winner.  Among pairwise-correct object-decoy rows, the mean belief-minus-
reality score margin is `+2.88`, yet 75/90 generations emit reality.  This is a
real score/generation interface dissociation induced by the object topology.

The role-decoy cell provides the matched negative control: 14 hidden score
failures but zero generation errors across 231 pairwise-correct rows.  Thus the
remaining pooled uncertainty is not sampling noise alone; it is a topology-
conditional mismatch between candidate scoring and free generation.

## Repair implication

The valid next repair is a new, explicitly frozen generation intervention that
keeps the world and candidates fixed but makes the target source explicit in
the answer suffix (for example, “answer only the queried character's believed
location; do not answer the actual location”).  It must be run on the same
720-row query-aligned manifest, with the original suffix retained as a paired
control.  Success would mean that the object-decoy reality override falls while
role-decoy outputs remain unchanged; it would not erase the original result.

The intervention is not run in this turn because the host CUDA/NVML mismatch
currently leaves the named Qwen checkpoint unavailable for a complete 720-row
generation replay.  A CPU probe would not be a valid substitute for the frozen
model run.  The machine-readable decomposition is
`results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_generation_mechanism_diagnosis.json`.

## Boundary

The pooled query-aligned estimate remains `+5.67 pp` with CI
`[−10.24, +22.91]`; no positive universal predictor is claimed.  The object
cell is a candidate mechanism for the remaining uncertainty, not a post-hoc
replacement gate.
