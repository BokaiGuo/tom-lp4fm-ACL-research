# Adjudicator C agent draft

Date: 2026-10-10

This directory contains an independent third-party AI adjudication draft for the
11 disagreements between the A2 and B agent drafts. Adjudicator C did not
participate in either earlier draft.

This is not genuine human adjudication. It is not eligible for E1, does not
freeze any candidate set, and does not authorize model scoring.

## Sources checked

Before adjudicating, C read both original construction protocols, all 11
corresponding rows in the original FANToM/OpenToM `candidate_constructor.csv`
files, the corresponding A2 and B draft rows, and `HUMAN_REVIEW_INDEX.md`.
Decisions were made from the original context, question, official candidates,
evidence quotes, and intervention constraints rather than by majority vote.

## Decisions

| Item | A2 | B | C | Position | Core reason |
|---|---|---|---|---|---|
| FAN-CAND-121 | uncertain | no | uncertain | third conclusion | Concrete methods are supported, but “learning habits/building a bond” is a philosophy or goal rather than a cleanly parallel method. |
| FAN-CAND-003 | yes | no | yes | A2 | Jerry has partial access; his heritage practice and an unsourced family routine provide distinct same-question alternatives. |
| FAN-CAND-004 | yes | no | yes | A2 | Silas's own safety explanation supplies a distinct parental-responsibility source answer. |
| FAN-CAND-005 | yes | no | yes | A2 | Jaden's two-parent upbringing supplies a matched caregiver source answer; grandparents are a plausible generic. |
| FAN-CAND-006 | uncertain | no | uncertain | third conclusion | “Love of solitude” overstates Lyric's report, and the Edwin transfer also needs revalidation. |
| FAN-CAND-008 | yes | no | yes | A2 | Harry Potter/J. K. Rowling is a clean matched source alternative to Russell's Agatha Christie titles. |
| FAN-CAND-009 | uncertain | no | yes | A2 | Mia's networking-core belief and the fuller unseen-detail reality are distinct partial/full meanings. |
| FAN-CAND-010 | yes | no | yes | A2 | Alaina's heard strategy set, fuller reality, Isabelle source, and generic program are distinct; one dominance word needs removal. |
| FAN-CAND-012 | yes | no | yes | A2 | Kira supplies a distinct goal-plus-method source answer matched to the Charlie question. |
| OTM-CAND-007 | yes | no | no | B | The proposed “after Damien exits” insertion point does not exist in the prose, whose actor/access sequence conflicts with the trace. |
| OTM-CAND-008 | yes | uncertain | yes | A2 | Brooklyn's drawer observation and unseen move remain intact; the prose/trace difference does not alter her belief. |

Counts: `yes=8`, `no=1`, `uncertain=2`. C supports A2 on 8 items,
B on 1 item, and gives a third conclusion on 2 items.

## Human-review hotspots

1. `FAN-CAND-121`: decide whether a training philosophy counts as a method.
   The current construction should not be promoted to yes without a cleaner
   source-bearing method candidate.
2. `FAN-CAND-006`: the official rival answer is not sufficiently literal.
   Lyric reports reading, imagined worlds, peace/quiet, and loneliness, not an
   unqualified love of solitude.
3. `OTM-CAND-007`: repairing the insertion requires resolving a source-data
   contradiction and therefore cannot be done silently during adjudication.
4. `OTM-CAND-008`: the semantic construction passes, but the required complete
   intervened context is still absent and must be recorded before freezing.

The row-level evidence, validity judgments, and required revisions are in
`adjudication.csv`.

## Authorization state

- `genuine_human_adjudication=false`
- `gate_eligible=false`
- `model_scoring_authorized=false`
- E1 gate: not run
- Model scoring: not run
