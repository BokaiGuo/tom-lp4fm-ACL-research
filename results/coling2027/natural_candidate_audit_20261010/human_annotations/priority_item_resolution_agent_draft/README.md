# Priority-item resolution agent draft

Date: 2026-10-10

This artifact resolves the four items highlighted after third-agent triage. It
is an AI-authored revision draft for human review, not a genuine-human final
decision.

## Decisions

| Item | Draft decision | Reason |
|---|---|---|
| `FAN-CAND-121` | exclude | The available independent-source content is a training philosophy or goal, not a cleanly parallel training method. |
| `FAN-CAND-006` | exclude | A literal reality answer can be repaired, but the Edwin-derived source answer transfers Edwin's autobiography into a claim about Lyric. No clean same-question independent-source alternative remains. |
| `OTM-CAND-007` | exclude | The story and trace disagree about who exited; the required insertion boundary cannot be recovered without editing source data. |
| `OTM-CAND-008` | retain with completed intervention | The complete intervened context, exact before/after anchors, corrected reality quote, and matched source/generic candidates are recorded in `priority_item_resolutions.csv`. |

## OTM-CAND-008 insertion

Insert exactly this one sentence as a new paragraph:

> A garden storage sign incorrectly said the potato was in the garden shed,
> while an empty picnic table stood nearby.

Insert it immediately after:

> Just as Sean arrived, Brooklyn had to leave for a moment, and she rushed out
> of the garden without noticing Sean's presence.

and immediately before the paragraph beginning:

> Being a considerate person, Sean wanted to make sure that Brooklyn wouldn't
> accidentally eat the potato.

The CSV contains the full resulting `intervened_context`; reviewers do not need
to reconstruct it manually.

## Authorization boundary

- `genuine_human_resolution=false`
- `human_review_status=pending`
- `gate_eligible=false`
- `model_scoring_authorized=false`

The human reviewer must confirm these four draft decisions before they can be
copied into any frozen constructor sheet.
