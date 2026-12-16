# Current state of evidence (2026-11-27)

One page, so the project's claims do not drift from what has actually been measured.
Everything below is exploratory (`real_data_exploratory_pilot`), not claim-eligible.

## Established, replicated across three splits

Design: 120 discovery worlds, 60 validation, 180 locked test. For each world the
record is rendered with each subset of four source sentences, both orders, plus a
no-record prior. Candidates scored with the mainline suffix contract.

Pre-registered predictions P1-P5 were written before the locked test was scored and
**all five held**:

| | Discovery | Validation | Locked test |
|---|---|---|---|
| P1 Qwen arbitration failure > 0.40, above Llama | 0.64 / 0.33 | 0.58 / 0.18 | 0.58 / 0.30 |
| P2 Phi < 0.15 | 0.05 | 0.03 | 0.05 |
| P3 access sentence, Qwen − Llama on `d` | +1.38 | +1.65 | +1.69 |
| P4 other-agent sentence negative on `d` | 4/4 | 4/4 | 4/4 |
| P5 no-access preference within ±0.15 | 0.15/0.87/0.97/1.00 | — | 0.16/0.84/0.99/1.00 |

Substantive content of that result, superseded in framing by the per-cell analysis below:

- Models answer direct source questions correctly and then weigh sources wrongly.
- Each source sentence moves the candidate it names by +13 to +30 nats.
- The sentence that licenses the belief answer ("did not observe the move") has an
  effect under one nat whose sign differs across checkpoints.
- Order matters, model-dependently (+6.26 nats for Qwen, ≈0 for Mistral).

## Per-cell decomposition (the strongest result; three splits)

Queried-belief winner rate by cell, placement sentence always present:

| Cell | Qwen | Llama | Mistral | Phi |
|---|---|---|---|---|
| placement only | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| + move | 0.15 / 0.05 / 0.16 | 0.87 / 0.88 / 0.84 | 0.97 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 |
| + other-agent | — / 0.10 / 0.21 | — / 0.75 / 0.51 | — / 0.77 / 0.91 | — / 1.00 / 0.99 |
| + access | 0.28 / 0.15 / 0.30 | 0.62 / 0.75 / 0.62 | 0.98 / 0.98 / 0.99 | 1.00 / 1.00 / 1.00 |
| full record | 0.13 / — / — | 0.47 / — / — | 0.84 / — / — | 0.88 / — / — |

Discovery / validation / locked test.

- Placement-only is exactly 1.00 in all 12 model-by-split cells. Reading is intact.
- The move sentence is what displaces Qwen: 1.00 to 0.05-0.16, in every split, while
  Mistral and Phi stay at 0.97-1.00.
- The access sentence recovers little (Qwen 0.16 to 0.30 on the locked test) and
  costs Llama 0.22.
- The other-agent sentence costs Llama the most (0.84 to 0.51).

## Withdrawn or unestablished

- **"Mention dominates across tasks."** Withdrawn. In the corrected cross-task arm all
  four models never follow a more-frequent minority label (rate 0.00), so mention is
  not a global counter.
- **"Epistemic access drives arbitration."** Refuted by the lattice data.
- **Mechanism.** Not established. Three interventions were tried and none passed a
  selectivity control: mean span ablation (the control span destroys the answer equally),
  attention knockout (the control span moves the belief score more than the target
  spans), and path patching (own delta +0.190 versus cross-world delta −0.081 with
  near-identical spread, on four usable rows). Pre-registered mechanism predictions are
  recorded as untested.
- **Universal cross-task effect.** Not established. Heuristic following is
  heterogeneous: 0.00 in demonstration-based label tasks; up to 0.81 mention-following
  and 1.00 recency-following in knowledge conflict for Mistral; and 0.25-0.45
  repetition-following in the fifth task where the correct answer is stated once and
  the wrong one repeated (one model highest, different one lowest than in the
  knowledge-conflict arm). No single per-model susceptibility trait explains the set.

## Move-sentence probe (what causes the displacement)

120 discovery worlds, 720 rows per model, condition A verified byte-identical to the
lattice P+M cell in all 120 worlds. Queried-belief winner rate:

| Condition | Qwen | Llama | Mistral | Phi |
|---|---|---|---|---|
| move names the reality candidate | **0.150** | 0.867 | 0.975 | 1.000 |
| move, new location not recorded | **1.000** | **1.000** | **1.000** | **1.000** |
| move names a non-candidate location | **1.000** | **1.000** | **1.000** | **1.000** |

The displacement happens only when the move sentence names another *licensed candidate*.
Asserting a move with no destination, or naming a location outside the candidate set
("amber cabinet", absent from all 3,480 lattice prompts, token-matched at 71.4 vs 71.9),
leaves every model at 1.000. So the effect is competition among the four licensed
candidates during scoring — not an extra sentence, not prompt length, not "a place was
mentioned".

| Model | Accuracy | Follows repetition (wrong) |
|---|---|---|
| Qwen2.5-7B | 0.733 | 0.267 |
| Llama-3.2-3B | 0.667 | 0.333 |
| Mistral-7B | 0.750 | 0.250 |
| Phi-3.5-mini | 0.550 | 0.450 |

Repetition moves a factual answer for a quarter to a half of items in every model, but
never dominates. Crucially the ordering differs from the knowledge-conflict arm
(Mistral 0.25 here vs 0.81 there), so the knowledge-conflict collapse is better
attributed to hedging phrasing than to repetition alone. Phi has the *lowest* ToM
arbitration-failure rate (0.05) and the *highest* repetition sensitivity here, so
"arbitration quality" is not one scalar per checkpoint.

## The sentence the evidence supports today

> Frozen instruction-tuned models extract every source correctly and then fail to
> weight sources by the relation the task licenses. What moves the answer instead is
> which locations are mentioned and in what order. The failure's size is a property of
> the checkpoint, is stable across three disjoint splits, and in a separate
> knowledge-conflict task appears as repetition- and order-driven answer changes for
> some checkpoints but not others.

## What would move this to a mechanistic or general claim

1. An intervention with a demonstrated selectivity control: path patching between the
   source span and the answer position with a length- and layer-matched control path,
   or a difference-in-means direction with a norm-matched random direction.
2. A cross-task arm where mention, recency and correctness are orthogonal in every
   task, plus a fifth task in which the correct answer is the less-mentioned option.
3. Scale: all current models are ≤ 7B and English-only.

## Files

- Behavioural result: `acl2027_source_arbitration_results_20261127.md`
- Pilot protocol and verdict: `acl2027_source_lattice_pilot_protocol_20261126.md`,
  `acl2027_source_lattice_pilot_verdict_20261126.md`
- Follow-up arms (cross-task v1/v2, ablation, knockout): `acl2027_followup_arms_verdict_20261127.md`
- Mechanism pre-registration: `acl2027_span_ablation_prereg_20261127.md`
- Code: `scripts/acl2027_source_lattice_pilot.py`, `scripts/acl2027_span_ablation.py`,
  `scripts/acl2027_attention_knockout.py`, `scripts/acl2027_crosstask_v2.py`
