# E1 agent-draft human review index

Date: 2026-10-10

These files are independent AI-agent preannotation drafts prepared for manual
review. They are not genuine human annotations, are not eligible for the E1
agreement gate, and do not authorize model scoring.

## Consolidated files

| File | Purpose |
|---|---|
| `all_item_human_review_registry.csv` | One row per source item (580 rows); fill the blank human decision fields during review. |
| `all_agent_draft_annotations_long.csv` | Full normalized annotation content (601 rows), retaining both independent drafts for 21 double-annotated items. |
| `all_annotation_summary.json` | Coverage, multiplicity, disagreement, and authorization summary. |
| `adjudicator_c_agent_draft/adjudication.csv` | Third-agent adjudication of all 11 A2/B disagreements, including evidence and required revisions. |
| `priority_item_resolution_agent_draft/priority_item_resolutions.csv` | Concrete resolution draft for the four post-adjudication hotspots, including the complete `OTM-CAND-008` intervened context. |

## Drafts

| Draft | Row-level file | Reviewed | FANToM | OpenToM | Yes | No | Uncertain |
|---|---|---:|---:|---:|---:|---:|---:|
| A2 | `annotator_a2_agent_draft/annotations.csv` | 8 | 4 | 4 | 6 | 1 | 1 |
| B | `annotator_b_agent_draft/annotator_b_agent_draft.csv` | 14 | 6 | 8 | 5 | 8 | 1 |
| A2 shared round | `annotator_a2_agent_draft/round2_annotations.csv` | 20 | 10 | 10 | 12 | 4 | 4 |
| B shared round | `annotator_b_agent_draft/round2_annotations.csv` | 20 | 10 | 10 | 4 | 13 | 3 |
| A2 remaining odd IDs | `annotator_a2_agent_draft/remaining_odd_annotations.csv` | 267 | 106 | 161 | 136 | 80 | 51 |
| B remaining even IDs | `annotator_b_agent_draft/remaining_even_annotations.csv` | 272 | 112 | 160 | 124 | 120 | 28 |

All 580 source-constructor rows now have at least one AI-agent draft. The merged
long-form file contains 601 rows because 21 items retain two independent drafts;
the other 559 items have one draft. No item is missing.

Use `all_item_human_review_registry.csv` as the 580-row review checklist. Use
`all_agent_draft_annotations_long.csv` to inspect the full candidate construction,
evidence, rationale, and both opinions where available. Do not collapse the 11
double-draft disagreements before human review.

Within the shared round, the agents agree on 10 eligibility labels and disagree
on 10. This raw 10/20 match is a human-review triage signal only; it is not an E1 agreement
statistic because neither draft is a genuine-human blinded validation sheet.

## Priority disagreement

| Item | A2 | B | C | Required human action |
|---|---|---|---|---|
| `FAN-CAND-121` | uncertain | no | uncertain | Decide whether the training-philosophy answer is semantically distinct from the concrete training-method reality answer; otherwise exclude. |

Shared-round eligibility disagreements:

| Item | A2 | B | C |
|---|---|---|---|
| `FAN-CAND-003` | yes | no | yes |
| `FAN-CAND-004` | yes | no | yes |
| `FAN-CAND-005` | yes | no | yes |
| `FAN-CAND-006` | uncertain | no | uncertain |
| `FAN-CAND-008` | yes | no | yes |
| `FAN-CAND-009` | uncertain | no | yes |
| `FAN-CAND-010` | yes | no | yes |
| `FAN-CAND-012` | yes | no | yes |
| `OTM-CAND-007` | yes | no | no |
| `OTM-CAND-008` | yes | uncertain | yes |

The third-agent decisions are now included in the 580-row registry, but they
must not be treated as genuine-human adjudication or as majority-vote truth.
Record the human decision and rationale directly against the original
constructor row.

## Priority-item resolution draft

The four post-adjudication hotspots now have executable draft resolutions:

| Item | Resolution draft | Rationale |
|---|---|---|
| `FAN-CAND-121` | exclude | No independent source supplies a clean, parallel training-method answer; training philosophy/bond is not a method. |
| `FAN-CAND-006` | exclude | The reality wording can be repaired, but Edwin's autobiography cannot cleanly support an identity-effect answer about Lyric. |
| `OTM-CAND-007` | exclude | Narrative and trace disagree about who exited, so the required insertion boundary is not recoverable without source editing. |
| `OTM-CAND-008` | retain with completed intervention | Exact before/after anchors, corrected evidence, single insertion sentence, and full intervened context are recorded in the resolution CSV. |

These are AI-authored resolution drafts. Their labels are mirrored in the
registry's `priority_resolution_*` columns; `human_final_label` remains blank.

## Suggested review order

1. Review the 11 disagreements listed above, starting with `FAN-CAND-121`.
2. Work through `all_item_human_review_registry.csv`, filling
   `human_final_label` and changing `human_review_status` only after checking the
   linked long-form draft against the original constructor row.
3. Review all rows marked `yes`, checking every evidence quote and intervention
   insertion against the original constructor sheet.
4. Review `uncertain` rows and all narrative/access-conflict exclusions.
5. Treat proposed semantic-plausibility scores as suggestions only.
6. After candidate construction is human-frozen, generate fresh randomized
   validation sheets with `scripts/build_natural_candidate_validation_pack.py`.
7. Obtain two independent genuine-human validation sheets before running
   `scripts/audit_natural_candidate_annotations.py` or any model scoring.

## Authorization state

- `genuine_human_annotation=false`
- `gate_eligible=false`
- `model_scoring_authorized=false`
- E1 agreement statistics: not computed
- Constructor draft coverage: 580/580 complete
- Third-agent disagreement adjudication: 11/11 complete (`yes=8`, `no=1`, `uncertain=2`)
- Priority-item resolution drafts: 4/4 complete (`exclude=3`, `retain=1`)
- Human review status: pending for 580/580
- E1 status: blocked pending human construction review and subsequent blinded
  human validation
