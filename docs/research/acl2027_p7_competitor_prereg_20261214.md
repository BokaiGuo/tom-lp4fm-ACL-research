# P7: competitor language (pre-registered)

**Date:** 2026-12-14
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p7_competitor.py`
**Motivated by:** P6 (`docs/research/acl2027_p6_access_prereg_20261213.md`)

## Why

P6 concluded that "a competing source removes 0.509 of accuracy when the licensed source is the
moved-to location, and the failure is a default under competition". That conclusion rests on one
competitor sentence per world — and the sentence was topology-dependent, so P6 silently pooled two
different kinds of competitor. Re-splitting P6 by that hidden factor:

| access | competitor language | isolated | with competitor | Δ |
|---|---|---|---|---|
| observed | report (evidence-like) | 0.850 | 0.217 | −0.633 |
| observed | directory (non-evidence) | 0.733 | 0.350 | −0.383 |
| not_observed | report | 0.500 | 0.700 | +0.200 |
| not_observed | directory | 0.600 | 0.517 | −0.083 |

A non-evidence competitor removes 0.383 as well. So a large share of P6's effect may be generic
dilution by an extra named candidate rather than competition between licensed sources. This matters
because the two readings have different consequences: dilution is a candidate-set-size effect, which
sits with P3b's 0.09-per-location result; licence competition is an arbitration effect, which is the
programme's original claim.

## Design

Access is crossed with competitor *language*, holding the named role fixed at `other_agent`.

| competitor | sentence |
|---|---|
| `none` | — |
| `report` | "M gave O a location report placing the X in the A; Q did not get it." |
| `directory` | "O's directory associates the X with the A; this is a catalogue association, not a move record." |
| `label` | "A detached inventory label on the X names the A; the label is not evidence of any move at all." |

Because the role is constant, a difference between the three languages is a licensing effect and a
difference from `none` is dilution.

Conditions: 2 access × 4 competitor = 8, 120 worlds, 960 rows per model.

**Length.** Wordings were chosen by search to minimise spread: means are 108.0 / 106.2 / 104.8
(`not_observed`) and 107.0 / 105.2 / 103.8 (`observed`), a 3.2-token spread across the three
languages. This is not exact and is reported with every result; a language difference smaller than
the token difference is not interpreted.

**Build checks.** Both licensed locations present in every row; `other_agent` absent from every
`none` row and present in every competitor row; the correct role recorded per row rather than
assumed.

## Predictions

**P7-1 (dilution is real).** In `observed`, all three competitor languages reduce accuracy relative
to `none` by at least 0.10.

**P7-2 (licensing adds something).** `report` is at least 0.10 below both `directory` and `label`.
If the three languages fall within 0.10 of each other, licensing adds nothing beyond the extra
candidate.

**P7-3 (the asymmetry replicates).** The reduction is larger in `observed` than in `not_observed` for
every competitor language, reproducing P6's directional asymmetry under controlled wordings.

## Decision rule

- If P7-1 holds and P7-2 fails, **P6's "competing source" framing is withdrawn**. The collapse is
  dilution by an extra named candidate, and P7 joins P3b as evidence that candidate *count* is the
  operative variable. The programme's arbitration claim then survives only in the weak sense that
  access is read in the clean case — which P6 established and which P7's `none` row re-tests.
- If P7-2 holds, licensing does matter and P6's reading stands, with the language difference sized
  explicitly against the 3.2-token length difference.
- If P7-1 fails for `label` while holding for `report` and `directory`, dilution depends on how
  plausible the extra candidate is, which would be a third mechanism and would need its own
  follow-up before anything is claimed.
- P7-3 failing would mean P6's asymmetry was an artefact of its pooled competitor sentence, and the
  "default under competition" description would be withdrawn along with it.

---

## Outcome (scored 2026-12-14, Qwen3-8B)

`results/acl2027/p7_competitor_20261214/analysis.json`

| condition | accuracy | Δ vs none | `queried_belief` | `reality` | `other_agent` |
|---|---|---|---|---|---|
| not_observed none | 0.550 | — | 0.550 | 0.450 | 0.000 |
| not_observed report | 0.675 | **+0.125** | 0.675 | 0.150 | 0.175 |
| not_observed directory | 0.458 | −0.092 | 0.458 | 0.283 | 0.258 |
| not_observed label | 0.417 | −0.133 | 0.417 | 0.417 | 0.167 |
| observed none | 0.792 | — | 0.208 | 0.792 | 0.000 |
| observed report | 0.308 | **−0.484** | 0.433 | 0.308 | 0.258 |
| observed directory | 0.483 | −0.309 | 0.275 | 0.483 | 0.242 |
| observed label | 0.508 | −0.284 | 0.233 | 0.508 | 0.258 |

**The `none` rows replicate P6 exactly.** 0.550 and 0.792, to three decimals, from an independently
rebuilt probe. That is the stability check P5 demanded and it passes.

**P7-1 holds.** In `observed`, all three competitor languages reduce accuracy by at least 0.28:
report −0.484, directory −0.309, label −0.284. Dilution by an extra named candidate is real.

**P7-2 holds in `observed` and reverses in `not_observed`.** In `observed`, `report` sits 0.175 below
`directory` and 0.200 below `label`. In `not_observed`, `report` sits 0.217 *above* `directory` and
0.258 above `label`. Licensing is therefore not a constant penalty — its sign depends on which
source is licensed.

**P7-3 holds.** The reduction is larger in `observed` for every language: report −0.484 vs +0.125,
directory −0.309 vs −0.092, label −0.284 vs −0.133.

## Verdict

**Both mechanisms are real, and they are separable.**

Decomposing P6's pooled −0.509 in the `observed` direction:

| component | size | source |
|---|---|---|
| dilution by an extra named candidate | ≈ 0.30 | mean of `directory` (−0.309) and `label` (−0.284) |
| licensing, on top of dilution | ≈ 0.19 | `report` (−0.484) minus that mean |

So roughly 60% of P6's headline is candidate-count dilution and 40% is licence competition. P6's
framing was not wrong but it was two effects averaged, and P7 separates them.

The separation is clean because the two mechanisms act on different parts of the distribution.
`other_agent` rises to 0.242–0.258 under every competitor language and 0.000 without one — that is
dilution, and it is language-blind. The `belief`/`reality` split is where language lives: `report`
moves 0.158 from `reality` to `belief` relative to `directory` (0.433/0.308 against 0.275/0.483).

**The directional signature is the most informative part.** The `report` sentence raises the rate of
answering `queried_belief` in both access conditions — 0.675 in `not_observed` (where that is
correct) and 0.433 in `observed` (where it is wrong). It does not simply compete; it re-frames the
record as a chain of testimony and pulls the answer toward the queried agent's belief register. That
is why it helps in one direction and damages the other, and it is a different mechanism from the
language-blind candidacy of `directory` and `label`.

## Consequences

1. P6's conclusion stands but its magnitude splits: a competing source costs ≈0.48 in the `observed`
   direction, of which ≈0.30 is an extra candidate and ≈0.19 is licence competition.
2. The programme's original arbitration claim is neither confirmed nor refuted by P6 alone; it is
   confirmed by P7's decomposition, at about 40% of the effect it was credited with.
3. P3b's 0.09-per-location result and P7's dilution component are the same mechanism measured two
   ways, which is the first independent corroboration either has had.

## Limits

The three languages differ by 3.2 tokens, with `report` longest. Its extra 0.175 over `directory` is
well above that, but the length ordering matches the effect ordering and cannot be ruled out as a
contributor. One checkpoint, one corpus, `claim_eligible: false`.
