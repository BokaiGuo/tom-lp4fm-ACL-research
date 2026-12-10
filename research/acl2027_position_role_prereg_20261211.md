# Position versus role: pre-registered predictions (before build and scoring)

**Date:** 2026-12-11
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_position_role_probe.py`
**Written before any row of this probe is built or scored.**

## Why

Two probes have narrowed the effect to a single rule. A non-candidate location never
displaces the answer, even when it shares the winning candidate's head noun
(`other` = `shared` = `norec` = 1.000 on all five checkpoints). And when the move sentence
names a different candidate, the answer becomes **that** candidate: `other_agent` 0.858 and
`object_distractor` 0.850 for Qwen2.5-7B, with `reality` at exactly 0.000 when it is not
the named one.

Every condition so far, however, has exactly **one** candidate-naming sentence besides the
placement. So "the last candidate mentioned wins" and "the candidate named by the move
sentence wins" are the same prediction. This probe separates them.

## Design

Placement sentence always first. Then two candidate-naming sentences in one of two orders,
and with the two candidates assigned to the two sentence types in both ways:

| Condition | Sentence order | Move names | Report names | Last-mentioned |
|---|---|---|---|---|
| `move_first_A` | M, O | other_agent | object_distractor | object_distractor |
| `report_first_A` | O, M | other_agent | object_distractor | other_agent |
| `move_first_B` | M, O | object_distractor | other_agent | other_agent |
| `report_first_B` | O, M | object_distractor | other_agent | object_distractor |

`M` is the move sentence with its destination substituted; `O` is the world's own report
or directory sentence with its location substituted (same template family the world uses in
the lattice, so the manipulation is the location only). Each condition is also run with the
access sentence `T` appended after both, which names no candidate and therefore cannot
affect the position/role contrast.

960 rows per model (120 worlds × 4 conditions × 2 tail settings).

**Identity checks at build time.** Both sentences must name exactly the intended candidate
string and neither may contain the other's string; `T` must mention neither; every prompt
must contain the move-naming string exactly once and the report-naming string exactly once.
The build refuses otherwise.

## Predictions

**P-P1 (role rule).** The winner is the candidate named by the **move** sentence in all
four conditions. Numerically: for Qwen2.5-7B, the move-named candidate's win rate is
≥ 0.60 in all four, and the last-mentioned candidate's win rate is ≥ 0.60 in exactly the
two conditions where it coincides with the move-named one.

**P-P2 (position rule).** The winner is the **last-mentioned** candidate in all four
conditions, i.e. it flips between `move_first_A`/`report_first_B` and the other two.

**P-P3 (mixed).** Neither rule holds uniformly; the winner differs by condition in a way
that depends on sentence type, which would indicate sentence-type weighting rather than a
pure positional or syntactic rule. Reported as-is, with the full winner distribution.

**P-P4.** Phi-3.5-mini stays at 1.000 in every condition (no displacement), and Mistral
stays ≥ 0.90; a drop there would indicate the substitution introduced an artefact.

## The discriminating statistic

For each condition: `p(move-named)` and `p(last-mentioned)`. The two are equal only when
the move sentence is last. The conditions where they differ are `move_first_A` and
`move_first_B`; those two carry the entire test.

## What each outcome licenses

| Result | Reading |
|---|---|
| Move-named wins everywhere | The rule is syntactic: the move sentence sets the answer, position is secondary. This is the stronger and cleaner claim, and it makes the earlier +6.26 nat order effect a separate phenomenon. |
| Last-mentioned wins everywhere | The rule is positional: recency of candidate mention sets the answer, and the move sentence matters only because it has been last in every earlier design. All earlier results would be re-read as recency effects. |
| Mixed | Sentence-type weighting; the paper reports it as such and does not choose between the two simple rules. |

This is the last of the three confounds the programme has been carrying (candidatehood,
lexical overlap, position-versus-role). Whatever it returns, the behavioural statement in
the paper can be made without a hidden alternative.
