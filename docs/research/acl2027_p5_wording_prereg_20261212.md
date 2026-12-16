# P5: wording sensitivity (pre-registered)

**Date:** 2026-12-12
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p5_wording.py`
**Motivated by:** P4 (`docs/research/acl2027_p4_domain_transfer_prereg_20261212.md`)

## Why

P4 produced the largest effect in the programme by accident. Three structurally identical frames —
an agent, an overnight archive, a signed manifest — with the same four candidates, the same roles
and nearly the same length, gave conflict effects of −0.083, −0.817 and −0.067. The same quantity
moved by roughly 0.75 depending on the wording.

If that is not an artefact of those particular sentences, then every effect size the programme has
reported is a property of one wording rather than of a checkpoint, and the paper must report
ranges. This set localises the swing: which sentence is doing it, and is the move sentence special.

## Design

One baseline record, then exactly one sentence slot replaced at a time by one of three paraphrases.
Relational content, the four candidates, and the number of named locations are held fixed.

| slot | what varies |
|---|---|
| `P` | the placement sentence — verb ("placed" / "put" / "left"), and how the witness is described |
| `M` | the move sentence — verb ("moved" / "relocated" / "carried" / "took out of") and clause order |
| `T` | the not-observed line — "did not observe" / "saw none of this" / "not observed by" |
| `Q` | the question — "think" / "would say" / "believe" / "take to be" |

Baseline + 4 slots × 3 paraphrases = 13 conditions, 120 worlds, 1560 rows per model.

**Length control.** Every variant is measured under the scoring tokenizer before scoring: means
range 79.3 to 86.3 tokens against a baseline of 82.3, a 7-token spread across thirteen conditions.
This is not the exact matching P3b achieved and it is reported with every result; the paraphrase
that moves the answer most and its token count are always shown together.

## Predictions

**P5-1.** At least one slot produces a spread of ≥ 0.15 in `p(belief)` across its paraphrases. This
is the claim that P4's swing is a general property of wording rather than of those three frames.

**P5-2.** The move sentence (`M`) produces the largest spread of the four slots. This is what the
eligibility account predicts: candidacy is conferred by the move sentence, so rewording it should
move the answer rate more than rewording the placement, the absence clause, or the question.

**P5-3.** The question wording (`Q`) produces the smallest spread. The question names no location,
so under the eligibility account it cannot change which candidates exist; only the placement, move
and absence clauses can.

**P5-4.** Every variant keeps `p(belief)` above 0.30. No paraphrase should collapse the task
entirely; a variant below 0.30 would indicate the rewording broke comprehension rather than
shifted the rate, and it is reported as such rather than as a sensitivity result.

## Decision rule

- If P5-1 and P5-2 hold, the effect size is a lexical fact centered on the move sentence. The paper
  reports every effect as a range over paraphrases, states the move sentence as the dominant lever,
  and withdraws any single-number effect size.
- If P5-1 holds but P5-2 fails (a different slot dominates), the swing is not about candidacy at
  all and the eligibility account loses its main quantitative prediction. The mechanism statement
  is then reduced to what P3b and P4 measure directly, with no claim about which sentence drives
  the rate.
- If P5-1 fails (all four slots under 0.15), P4's swing was specific to those three frames and
  there is no general wording sensitivity to report. The paper then states P4's result as a
  three-frame caveat and reports effect sizes as point values with that caveat attached.
- P5-3 failing would mean the question wording matters as much as the record, which would say the
  model is sensitive to the *form of the query* rather than to the candidates the record makes
  available. That would be a genuine finding and would need its own control.

---

## Amendment 2026-12-12: pronoun defect found during the first run, probe rebuilt

The first scoring run was stopped after its first chunk. A build audit of the paraphrase bank
found one defect:

**`P_3` named the queried agent's gender.** The variant read "…and {o} saw *her* do it." The
corpus deliberately uses gender-neutral constructed names (Alden Vale, Maren Ash, Celia Snow,
Briar Reed, Nadia Frost, Orson Knoll), so a gendered pronoun injects a cue that is not part of the
placement-sentence manipulation and is not controlled anywhere else in the programme. It was
replaced with "…and {o} watched the whole time."

No other variant contains a pronoun. Verified after rebuild: 0 of 1560 rows contain the old
phrasing, and all 13 variants still name exactly the two locations (`queried_belief`, `reality`)
and no third.

The abandoned run is retained at `results/acl2027/p5_wording_20261212/` (one chunk, 200 rows,
old probe hash) and is not used. The valid run writes to
`results/acl2027/p5_wording_v2_20261212/`. No prediction or decision rule changes.

---

## Outcome (scored 2026-12-12, Qwen3-8B)

`results/acl2027/p5_wording_v2_20261212/analysis.json`

| variant | p(belief) | loss goes to | tokens |
|---|---|---|---|
| baseline "think" | 0.692 | reality 0.308 | 82.3 |
| `P_1` "put … ; was watching at the time" | 0.833 | reality 0.167 | 84.3 |
| `P_2` "In front of O, Q placed …" | 0.925 | reality 0.075 | 81.8 |
| `P_3` "Q left … and O watched the whole time" | 0.950 | reality 0.050 | 84.3 |
| `M_1` "Once Q had gone, M relocated …" | 0.642 | reality 0.358 | 83.3 |
| `M_2` "Q having left, M carried …" | 0.558 | reality 0.442 | 82.8 |
| `M_3` "Later, with Q away, M took … out of … into …" | 0.850 | reality 0.150 | 86.3 |
| `T_1` "Q saw none of this" | 0.958 | reality 0.042 | 79.3 |
| `T_2` "None of the moves happened where Q could see them" | 0.858 | reality 0.142 | 83.8 |
| `T_3` "The moves were not observed by Q" | 0.692 | reality 0.308 | 80.8 |
| `Q_1` "Where would Q say …" | 0.175 | reality 0.825 | 82.3 |
| `Q_2` "What location does Q believe … in" | 0.825 | reality 0.175 | 84.3 |
| `Q_3` "Where does Q take … to be" | 0.267 | reality 0.733 | 83.3 |

Slot spreads in `p(belief)`:

| slot | min | max | spread |
|---|---|---|---|
| **Q (question)** | 0.175 | 0.825 | **0.650** |
| M (move) | 0.558 | 0.850 | 0.292 |
| T (absence) | 0.692 | 0.958 | 0.266 |
| P (placement) | 0.833 | 0.950 | 0.117 |

**P5-1 holds.** Three of four slots exceed 0.15; only the placement sentence falls short at 0.117.

**P5-2 fails.** The move sentence is not the largest lever. It is second, at 0.292 against the
question's 0.650 — the question moves the answer more than twice as far.

**P5-3 fails, in the extreme.** The prediction was that the question would move the answer least
because it names no location. It moves it most.

**P5-4 fails literally but not in substance.** `Q_1` (0.175) and `Q_3` (0.267) fall below the 0.30
floor. The floor was meant to catch "the rewording broke comprehension". It did not break: in
**every one of the thirteen variants, including both low ones, the loss goes entirely to
`reality`**, and `other_agent` and `object_distractor` win 0.000 of the time. A clean answer to a
named competing candidate is not a comprehension failure, and the floor mistook low accuracy for
collapse. Recorded as a protocol error.

## Verdict

The eligibility account loses its quantitative prediction. Candidacy is still conferred by naming —
the loss is always to `reality`, and never to a location the record does not present as the moved-to
place — but the **rate at which the conferred candidate wins is not set by the move sentence**. It
is set mostly by how the question is phrased.

Per the pre-registered rule: the mechanism statement is reduced to what P3b and P4 measure directly,
with no claim about which sentence drives the rate.

**What this establishes that is larger than the hypothesis it refuted:** every sentence in the prompt,
including the question, changes the answer rate, and the question — the part that names no location
and was treated as fixed apparatus across the entire programme — is the single largest lever at
0.650. The most-reported quantity in this literature, belief accuracy under a "where does X think"
question, is more sensitive to the choice of interrogative than to the checkpoint. "Where would X
say" and "what does X believe" differ by 0.650 on identical records.

Consequences for reporting:

1. No effect size in the programme may be reported as a point value. Every one is a property of one
   interrogation, and the spread across four of them is 0.650.
2. The social frame's numbers (0.692, 0.775, 0.200, 0.283) must be reported with the phrasing that
   produced them attached, and P4 already showed a near-identical rewording moving them by 0.75.
3. The eligibility structure is the stable thing: across thirteen rewordings, the answer is always
   either the recorded location or the current one, never the association or the label. That is the
   only quantity in this probe that did not move.
