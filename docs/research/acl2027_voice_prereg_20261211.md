# Voice probe: active versus passive record sentences (pre-registered)

**Date:** 2026-12-11
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_voice_probe.py`
**Written before any row is built or scored.**

## Why

Every result so far manipulates *which location string appears*, holding sentence form fixed.
Voice changes what our account says should be irrelevant — the syntactic role of the agents
— while holding the named locations constant. If the displacement survives passive voice
unchanged, the "the named candidate wins" rule is about the location string, not about who
did what. If it weakens under passive voice, agent salience contributes and the rule needs
qualifying.

This also bears on the earlier comprehension-difficulty objection: passive sentences are
harder to process, so a null here is the stronger result.

## Design

Two sentences change voice independently: the placement sentence `P` and the move sentence
`M`. The other sentences (report/directory, object marker, access) stay in their original
form, so the manipulation is confined to `P` and `M`.

| Condition | P | M |
|---|---|---|
| `AA` | active (lattice) | active (lattice) |
| `AP` | active | passive |
| `PA` | passive | active |
| `PP` | passive | passive |

Active forms are the lattice sentences verbatim:

- `P`: `{q} placed the {x} in the {QB} while {o} observed the placement.`
- `M`: `After {q} left, {m} moved the {x} from the {QB} to the {RE}.`

Passive forms keep every content word and every location string, changing only the
grammatical construction:

- `P`: `The {x} was placed in the {QB} by {q} while the placement was observed by {o}.`
- `M`: `After {q} left, the {x} was moved from the {QB} to the {RE} by {m}.`

Cells: `PM` (placement + move) and `FULL` (placement + move + report + object + access).
8 prompts per world, 120 discovery worlds, 960 rows per model.

**Identity check.** `AA` × `PM` must reproduce the lattice `M1O0D0T0_target_first` prompt
byte for byte in all 120 worlds; the build refuses otherwise.

**Length check.** Passive forms are longer. Mean prompt token counts are reported per
condition under each panel tokenizer; if any two conditions differ by more than 15% the
result is reported as token-confounded and the voice contrast is not interpreted alone.

## Predictions

**P-V1.** `AA` × `PM` reproduces the baseline: Qwen2.5-7B 0.150, Llama-3.2-3B 0.867,
Mistral-7B 0.975, Phi-3.5-mini 1.000, Qwen3-8B 0.508.

**P-V2 (the load-bearing one).** For Qwen2.5-7B, the four conditions span at most 0.15:
no voice combination moves the queried-belief rate away from the `AA` value by more than
0.15. This is the prediction the "named candidate" account makes, and it is the one that
would make voice a robustness result rather than a finding.

**P-V3.** If passive `M` reduces displacement, `AP` and `PP` exceed `AA` by at least 0.20
for Qwen2.5-7B — agent demotion makes the move sentence's destination less decisive.

**P-V4.** If passive `P` matters, `PA` and `PP` differ from `AA` while `AP` does not —
i.e. the placement sentence's construction, not the move sentence's, drives it.

**P-V5.** Mistral and Phi stay ≥ 0.90 in every condition; a drop there means the passive
constructions introduced a comprehension confound rather than isolating voice.

## What each outcome licenses

| Result | Reading |
|---|---|
| All four within 0.15 (P-V2) | Voice is inert; the rule is about the location string. The comprehension-difficulty objection is answered for this dimension too. |
| Passive `M` raises the rate (P-V3) | Agent salience contributes; the account narrows to "the destination is decisive when the mover is syntactically prominent". |
| Passive `P` is what matters (P-V4) | The placement's framing controls how the competing location is weighed; reported as a distinct finding. |
| Everything moves | Voice is a strong moderator and the "named candidate" rule must be stated relative to construction. |

## Guard

Passive forms are longer and syntactically harder. If `PP` and `AA` differ only in token
count and `PP` also drops on Phi and Mistral (P-V5 fails), the probe cannot separate voice
from difficulty, and it is reported as inconclusive rather than as a voice effect.
