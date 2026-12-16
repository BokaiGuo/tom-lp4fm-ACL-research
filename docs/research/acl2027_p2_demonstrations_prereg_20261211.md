# P2: demonstration selection (pre-registered)

**Date:** 2026-12-11, amended 2026-12-12
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p2_demonstrations.py`

## Why

In-context demonstrations are the only intervention in the programme that has moved a frozen
checkpoint. The question is why. Two readings are compatible with the same accuracy lift:

- **program reading** — a demonstration shows which *source* to answer from for this world
  topology, and that knowledge transfers to new worlds;
- **near-neighbour reading** — a demonstration supplies surface material that shifts the
  continuation for lexical reasons, with no transferable policy behind it.

These differ in prediction, not just interpretation. The program reading says the *content* of
the demonstration's source choice matters and the *selection* of which worlds to show matters;
the near-neighbour reading says both are irrelevant and any fluent demo of the same length does
the same thing.

## Design

Five arms, identical prompt template, identical demonstration count, identical test items
(60 validation worlds). Only the demonstration set and displayed answers vary.

| Arm | Demonstrations |
|---|---|
| `random` | first `k` discovery worlds, each with its correct answer |
| `similar` | first `k` discovery worlds whose topology matches the test world |
| `coverage` | greedy choice maximising the number of source policies eliminated |
| `cf_random` | first `k` discovery worlds, displayed answer deliberately wrong |
| `crt` | greedy choice maximising *weighted* elimination, weights from the model's own discovery errors on a disjoint split |

`cf_random` is the control that separates "demonstrations change the output distribution" from
"demonstrations teach a policy": it proves the format and length are matched while the content is
counterfactual.

**Policy space.** 4 topologies x 5 rival roles = 20 policies, each read as "on worlds of
topology T, answer role R". A demonstration showing world `w` with answer `queried_belief`
eliminates every rival policy keyed to `w`'s topology. Policies keyed to other topologies are
untouched, which is what makes selection non-degenerate in principle.

**Weights.** Estimated from the model's errors on the discovery split
(`mainline_exploratory_a/<model>/scores.jsonl`), which is disjoint from the validation test
items. Non-uniform by construction: the estimated mass concentrates on `reality`
(0.10-0.15) and `other_agent` (0.07-0.15), with `last_mentioned` small (0.02-0.09) and
`first_mentioned` / `majority_mention` at zero. Eight of 20 policies carry weight.

## Amendment 2026-12-12: shot count reduced 8 -> 3 after a saturation check

The first version used `k = 8`. A build-time check showed weighted elimination reached **1.000**
in *both* selection arms — every policy with non-zero weight was already eliminated before the
test item was ever scored. With four topologies and eight demonstrations, saturation is
arithmetic, not empirical: four demonstrations of the four topologies suffice. Under saturation
the arms differ only in corpus position and the experiment cannot distinguish the two readings.

Coverage was therefore computed as a function of `k`:

| k | greedy (policy frac) | similar | random | greedy (weighted) | similar | random |
|---|---|---|---|---|---|---|
| 1 | 0.15 | 0.15 | 0.10 | 0.25 | 0.25 | 0.10 |
| 2 | 0.30 | 0.15 | 0.15 | 0.54 | 0.25 | 0.25 |
| 3 | 0.45 | 0.15 | 0.15 | **0.81** | 0.25 | 0.25 |
| 4 | 0.60 | 0.15 | 0.15 | 1.00 | 0.25 | 0.25 |

`k = 3` is the largest count at which no arm is saturated and the selection arms are maximally
separated from the controls (0.81 vs 0.25 weighted). The build now uses `k = 3`. This is recorded
as a protocol change made *before* any P2 scoring run; no P2 scores exist.

## Predictions

**P2-1.** Weighted selection beats random selection by at least 0.10 accuracy: `crt > random`.

**P2-2.** Content matters, not just format: `crt > cf_random` by at least 0.10.

**P2-3.** Weighting adds nothing over plain coverage: `|crt - coverage| < 0.05`. This is a null
prediction and is the one that would count against the program reading's finer specificity.

**P2-4.** Topology matching adds nothing over random: `|similar - random| < 0.05`.

## Decision rule

- `P2-2` holding is the load-bearing one. If the model is unmoved by a counterfactual
  demonstration of the same form and length, demonstrations are carrying program content.
- If `P2-1` and `P2-2` hold but `P2-3` fails, the demonstrations transmit "answer from the
  belief location", not the model's own error profile. That is a weaker but still real claim and
  the paper should say so.
- If `P2-1` fails and `P2-2` holds, any fluent demonstration of the correct answer works and the
  demonstration is a hint, not a policy. The programme's ICL lever would then be
  non-diagnostic and should be dropped.
- If `P2-1` holds with `crt ≈ coverage`, the weighted version adds cost without information and
  the simpler arm becomes the reported one.

---

## Amendment 2026-12-12 (second): three construction defects found by a post-scoring audit

The first scored run returned 1.000 on all four correct-answer arms and 0.717 on
`cf_random`. A ceiling that flat is a reason to audit the prompt, not to report a result. The
audit found three defects in the *build*, not in the model:

1. **`random`, `similar` and `cf_random` were not sampling worlds.** The pool was
   `[(world, cell) for world in discovery for cell in CELLS]` and the arms took `pool[:3]`,
   which is the first world in three different cells (PM, PO, PD), not three worlds. Verified:
   60 of 60 prompts in those three arms contained exactly one distinct demonstration world.
   The two greedy arms were unaffected (three distinct worlds). This alone makes the arms
   incomparable, because a demonstration set built from one world shows three *views of one
   record* rather than three instances of a policy.

2. **The task instruction was repeated before every demonstration.** `demo_prompt` emitted the
   `TASK` line and `test_prompt` emitted it again, so every prompt carried the sentence "Answer
   the final question with one location phrase only." four times. This is not a normal few-shot
   shape and is the most likely cause of the ceiling: a repeated instruction between examples
   is a much stronger constraint than the same instruction stated once.

3. **`cf_random` showed an answer that was absent from its own record.** The arm demonstrates
   the `reality` role, but cells `PO` and `PD` contain no move sentence, so the reality location
   never appears. Two of the three counterfactual demonstrations were therefore incoherent:
   "Answer: teal warehouse" for a record that never mentions teal warehouse.

**Fixes.** Demonstrations are now drawn from distinct worlds (`head()` and `greedy()` both
enforce a used-world set); `demo_prompt` no longer carries a `TASK` line, so the instruction
appears exactly once; `cf_random` draws only from cells whose record actually names the
demonstrated role. The build now refuses to emit a prompt if a demonstration repeats a world or
shows an answer absent from its own record.

**Post-fix verification.** 300 rows; every arm uses 3 distinct worlds; exactly one `TASK`
occurrence per prompt; 0 of 900 demonstrated answers absent from their own record. Prompt
lengths are now 1478 (random), 1478 (cf_random), 1484 (similar), 1868 (coverage, crt) characters.

**The 1.000 is withdrawn.** It was produced by a build with defect 2 present in all arms and
defect 1 present in three of five, and it cannot be attributed to the arms' intended
manipulation. The scored run is retained at
`results/acl2027/p2_demonstrations_20261211/` as an audit trail; the corrected run writes to
`results/acl2027/p2_demonstrations_v2_20261212/`. No prediction or decision rule in this
protocol changes; the experiment is simply scored for the first time on a valid build.

---

## Outcome (corrected build, 2026-12-12)

`results/acl2027/p2_demonstrations_v2_20261212/analysis.json`. Zero-shot validation baseline on
the same 60 worlds is **0.350**.

| arm | accuracy | mean prompt tokens |
|---|---|---|
| random | 1.000 | 312 |
| similar | 1.000 | 311 |
| coverage | 1.000 | 392 |
| cf_random | 0.167 | 312 |
| crt | 1.000 | 392 |

**P2-1 does not hold.** `crt` and `random` are both 1.000; the difference is 0.000 against a
predicted 0.10. This is a ceiling, not a null: every arm that shows a correct answer reaches
60/60, so the selection strategies cannot be ordered. The experiment is uninformative about
selection rather than negative about it.

**P2-2 holds, and by more than the corrected build suggested.** `crt` 1.000 against
`cf_random` 0.167, a difference of 0.833 against a predicted 0.10.

**P2-3 holds.** `|crt - coverage|` is 0.000, inside the 0.05 null band.

**P2-4 holds.** `|similar - random|` is 0.000.

**The counterfactual arm is below the no-demonstration baseline.** 0.167 against 0.350. Three
demonstrations that name the *current* location as the answer drive accuracy down by 0.183
relative to showing no demonstrations at all. That is the signature of faithful copying: the
model adopts the source the demonstrations name, so a wrong demonstration is worse than silence.
Under the defective build this arm sat at 0.717 — above the baseline — which is a further
indication that the old build was not doing to the model what the arms claimed.

## Verdict

The pre-registered rule's second branch applies: **P2-1 fails while P2-2 holds, so any fluent
demonstration of the correct answer works and the demonstration is a hint, not a policy. The
ICL lever is non-diagnostic and is dropped.**

What the data do establish, and what the paper should carry forward:

1. Demonstrations transmit the answer source faithfully — correct demonstrations reach ceiling,
   a counterfactual demonstration lands *below* the no-demonstration baseline.
2. There is no selection gradient: three demonstrations of the correct answer saturate the
   effect regardless of which worlds they come from, whether they are topology-matched, or
   whether they are chosen to eliminate the model's own error policies.
3. Therefore "choose better demonstrations" is not an available lever, and the CRT hypothesis —
   that a program-discriminating demonstration set would teach the relational structure rather
   than the answer — receives no support from this design.

The constructive reading is that the demonstration effect and the candidate-set failure are two
descriptions of the same thing: the model adopts whichever location the context places in the
answer slot. That is consistent with P3b's finding that a location accumulates candidacy by
being named in a move (about 0.09 per location) and not otherwise.

This does not license the claim that demonstrations teach *nothing*. It licenses the narrower
one that demonstration choice has no measurable effect once the demonstration format is held
fixed, which is all the present design can see.
