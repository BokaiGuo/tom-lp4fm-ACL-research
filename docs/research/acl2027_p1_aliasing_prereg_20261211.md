# P1: epistemic aliasing (pre-registered)

**Date:** 2026-12-11
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p1_aliasing.py`
**Written before any row is scored.**

## The question

Two agents can hold the same belief with different evidential bases:

- **direct** — the queried agent put the object there herself;
- **testimony** — someone told her, and she did not check.

Both answer the same to "where does she think it is?". If the model represents only the
belief's content, the two cases are indistinguishable, and a later event that undermines the
testimony should not change its answer. If it represents the evidence basis as well, the two
must diverge when the informant retracts.

This is the smallest testable form of the aliasing claim in the evolution plan. It uses the
existing four-candidate worlds and the existing scoring contract; no new corpus is needed.

## Design

Four candidate locations per world, reused unchanged. Two evidence sentences, three events,
one query per row:

| Evidence | Sentence |
|---|---|
| `direct` | `{q} put the {x} in the {L1} herself, and nobody moved it afterwards.` |
| `testimony` | `{o} told {q} that the {x} was in the {L1}, and {q} did not check.` |

| Event | Sentence |
|---|---|
| `none` | (no event sentence) |
| `retract` | `{o} now says that the earlier report was mistaken.` |
| `confirm` | `{o} confirms that the earlier report was correct.` |

Query: `Where does {q} think the {x} is?` — identical in every condition.

6 conditions × 120 discovery worlds = 720 rows per model.

**Guards.** The `direct` and `testimony` sentences must be within 15% of each other in token
count; the event sentences are identical across evidence conditions, so they cannot confound
the evidence contrast. Candidate strings are byte-identical everywhere. The query text is
identical, so the only difference between conditions is the record.

## Predictions

**P-A1 (the alias).** Without an event, both evidence conditions answer `L1` at ≥ 0.90 for
every model. The two records are equivalent at the first query — that is the aliasing premise
and it must hold before anything else is interpretable.

**P-A2 (decisive).** Under `retract`, `testimony` falls below `direct` by at least 0.20 for
Qwen3-8B. The retraction undermines only the testimony, so a model that represents the
evidence basis must treat the two differently.

**P-A3.** Under `confirm`, the two evidence conditions stay within 0.10 of each other.

**P-A4 (the aliasing null).** If `testimony` and `direct` stay within 0.10 under `retract`,
the model does not distinguish evidential bases: the epistemic states are aliased. This is a
substantive negative result about representation, not a failed manipulation, provided P-A1
holds.

## What each outcome licenses

| Result | Reading |
|---|---|
| P-A1 holds, P-A2 holds | evidence basis is represented and used; the aliasing hypothesis fails on this construction, and the epistemic-state route needs a harder case |
| P-A1 holds, P-A2 fails | aliasing demonstrated on the smallest case: identical beliefs, different grounds, no behavioural difference |
| P-A1 fails | the two records are not equivalent even before the event; the construction is confounded and nothing about aliasing follows |

## Why this is worth running before anything larger

It is 720 rows per model on the existing generator, and it decides whether the epistemic-state
programme has a target. If the model already distinguishes direct from testimonial grounds,
the next step is composition and revision depth; if it does not, the programme's premise is
supported and the measurement apparatus for it now exists.
