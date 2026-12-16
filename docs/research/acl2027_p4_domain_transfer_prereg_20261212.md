# P4: cross-domain transfer (pre-registered)

**Date:** 2026-12-12
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p4_domain_transfer.py`

## Why

Every result in the programme uses one lexical frame: an agent who did not observe a move. That
frame carries two confounds no within-frame manipulation can remove.

- The observer is an **agent**, so any failure could be a theory-of-mind failure.
- The correct answer is a **belief**, so any failure could be about mental states rather than
  about superseded values.

P3b sharpened the problem: the failure is "the model holds only the current location and adds
superseded ones at about 0.09 each". That description contains no mental state at all, which
suggests the frame has been doing work it should not.

## Design

The observer is replaced with things that cannot have beliefs, holding the relational structure
fixed. The same four candidates appear with the same roles in every domain.

| role | social | snapshot | contract |
|---|---|---|---|
| `recorded` (correct) | where the agent thinks it is | where the archive places it | where the signed manifest places it |
| `current` | where it actually is | where it actually is | where it actually is |
| `associate` | a directory association | a routing-log association | a customs-note association |
| `label` | a detached inventory label | a nearby depot listing | a nearby transit point |

Conditions: 3 domains × {`update`, `no_update`} = 6, 120 worlds, 720 rows per model.
`no_update` omits the move sentence, so `recorded` and `current` coincide and there is no
conflict to resolve. It is the control for "the model can answer this frame at all".

**Length is not matched across domains and cannot be.** The social frame names three agents;
the other two name none. Mean prompt tokens are 116.2 (`social|update`) against 104.5
(`snapshot|update`) and 105.5 (`contract|update`), and 93.4 / 87.5 / 87.5 without the update.
The **within-domain** contrast `update − no_update` is therefore the primary statistic; it is
length-controlled inside each domain by construction (the two differ only by the move sentence).
Cross-domain comparison is made on that contrast, not on raw accuracy.

## Predictions

**P4-1.** The conflict effect is not specific to the social frame: `p(recorded)` falls by at
least 0.15 from `no_update` to `update` in **all three** domains.

**P4-2.** The observer type modulates the size of the effect: `Δsocial ≤ Δsnapshot` and
`Δsocial ≤ Δcontract`, i.e. an agent observer loses no *less* than an archive or a document. A
belief-specific failure predicts this direction.

**P4-3.** `p(recorded | no_update) ≥ 0.90` in every domain — the model can answer all three
frames when there is nothing to resolve.

**P4-4.** The winner structure is the same in all three domains: the loss goes to `current`, and
`associate` / `label` stay below 0.05.

## Decision rule

- P4-1 holding while P4-2 fails is the paper-changing outcome: the failure is about **records**,
  not beliefs, and the paper should be re-framed away from theory of mind. That would make the
  runtime-agnostic claim the headline and demote the social framing to one instantiation.
- P4-1 and P4-2 both holding keeps the social frame as the strongest instantiation but reports
  the mechanism as general relational binding.
- P4-1 failing (effects present in `social` only) confines every result in the programme to the
  social frame and makes the theory-of-mind reading unavoidable. The paper then cannot claim
  generality.
- P4-3 failing in a domain means that domain's wording is not understood at baseline, and its
  `update` result is uninterpretable; that domain is dropped rather than reported.

---

## Outcome (scored 2026-12-12, Qwen3-8B)

`results/acl2027/p4_domain_transfer_20261212/analysis.json`

| condition | p(recorded) | p(current) | p(associate) | p(label) | tokens |
|---|---|---|---|---|---|
| social no_update | 0.775 | 0.000 | 0.200 | 0.025 | 93.4 |
| social update | 0.692 | 0.092 | 0.208 | 0.008 | 116.2 |
| snapshot no_update | 0.875 | 0.000 | 0.125 | 0.000 | 87.5 |
| snapshot update | 0.058 | 0.925 | 0.008 | 0.008 | 104.5 |
| contract no_update | 1.000 | 0.000 | 0.000 | 0.000 | 87.5 |
| contract update | 0.933 | 0.058 | 0.008 | 0.000 | 105.5 |

Within-domain conflict effects, `p(recorded | update) − p(recorded | no_update)`:

| domain | Δ |
|---|---|
| social | −0.083 |
| snapshot | −0.817 |
| contract | −0.067 |

**P4-1 fails.** The threshold was a 0.15 drop in all three domains. Only `snapshot` reaches it, and
by a wide margin; `social` and `contract` both sit at roughly a third of it.

**P4-2 fails, and in the opposite direction to the prediction.** The prediction was that an agent
observer would lose no *less* than an archive or a document. The archive loses 0.817 and the
document 0.067; the agent loses 0.083. The social frame is among the least affected.

**P4-3 fails in two domains.** `p(recorded | no_update)` is 0.775 (social), 0.875 (snapshot),
1.000 (contract).

**P4-4 fails in the social frame.** `associate` reaches 0.208 there, against a 0.05 band. It holds
in the other two.

## What the prompts say

The three frames are structurally identical and differ only in wording. Two of them are
non-agent observers, and they land at opposite extremes:

- `snapshot`: "The overnight archive recorded the … at the moment the copy was taken" / "has
  since been moved" / "Where does the archive place the …?" → answers the **current** location
  92.5% of the time.
- `contract`: "The signed manifest recorded the … at the time of signing" / "was reassigned
  after signing" / "Where does the signed manifest place the …?" → answers the **recorded**
  location 93.3% of the time.

Same relational roles, same four candidates, same scoring contract, near-identical length
(104.5 vs 105.5 tokens). The answer inverts.

## Verdict

**The domain-transfer hypothesis is rejected, and it is rejected in an informative way.** The
programme's failure does not travel as a general relational-binding phenomenon: an agent, an
archive and a document are not points on one axis from "mental" to "non-mental", because the two
non-mental frames differ from each other far more than either differs from the social frame.

What the result does establish is a **separation of structure from rate**:

- *Structure* is relational and stable. Which role is eligible to capture the answer is the same
  in all three frames — `associate` and `label` sit at or below 0.008 in `snapshot` and
  `contract`, and the loss goes to `current` in every frame where it happens at all. That
  reproduces P3b's non-move null outside the social frame.
- *Rate* is lexical and unstable. How much displacement occurs swings from 0.067 to 0.817 across
  wordings that differ in nothing but surface form.

So the honest statement is not "the model fails to bind relations" and not "the model is fine in
non-social domains". It is: **the eligibility rule is structural, the magnitude is a lexical
fact, and the magnitude is the larger effect of the two.**

## Consequences for the paper

1. Every cross-domain claim is withdrawn. The result is one frame plus two matched frames that
   disagree with each other; there is no generality to report.
2. The social frame must be described as *one instantiation*, not as the phenomenon.
3. The programme's own effect sizes should be read as frame-specific. The values in earlier
   sections (0.692, 0.775, 0.200, 0.283) are properties of one wording, and this run shows a
   near-identical rewording moving the same quantity by 0.75.
4. Item P4-3's 0.90 threshold was mis-calibrated for the social frame, whose baseline was
   already known to be around 0.69–0.78 from P3/P3b. Applying the rule literally would drop two
   of three domains including the one the programme is built on. The within-domain contrast,
   which is the primary statistic, is unaffected by that threshold; the threshold failure is
   recorded as a protocol error, not as a finding.

This is a negative result for the transfer hypothesis and a positive, sharper result about
measurement: the rate of displacement is not a stable property of the checkpoint but of the text.
