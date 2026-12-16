# Programme evolution: from source arbitration to relational computation

**Date:** 2026-12-11
**Status:** planning document. No new measurement. All empirical statements below refer to
results already recorded in `acl2027_evidence_state_20261209.md` and the gate documents.

This document applies two external reviews to the programme as it actually stands. It
separates what they get right about our evidence, what they get wrong about our constraints,
and what the next eight weeks should be.

---

## 1. The convergent point of both reviews

Both reviewers reach the same conclusion by different routes:

> The unit of analysis has been the answer. It should be the **relational program** that
> produces the answer.

Review 1 arrives there through epistemic states: a static belief label aliases distinct
evidence structures, so predicting the label is the wrong objective. Review 2 arrives there
through binding and teaching: correct answers can be produced by several competing
relational programs, so a correct answer is a poor training signal.

The convergence matters because it explains four of our own negative results at once:

| Our result | What the scalar/answer-level framing predicted | What actually happened |
|---|---|---|
| `C_sep` fails on 5/5 checkpoints | coverage over rival *policies* predicts success | no relationship, sign flips (−2.64, +0.28, −0.30, −1.32, −1.02) |
| B1 composition fails 5/5 | binary relations compose into a ternary one | models answer the prior, or copy the intermediate term |
| Destination capture | the licensed source wins | the *named* candidate wins; `reality` gets 0.000 when not named |
| Instruction effect is checkpoint-specific | a licence mask can be supplied | only Qwen3-8B follows polarity (0.525 vs 0.042) |

Under a program-level account these are not four oddities. They are what you see when a
model selects a retrieval path by surface/positional cues rather than by the relation the
task licences.

## 2. Verdict on our claims

| Claim | Verdict | Reason |
|---|---|---|
| Extraction is intact, arbitration fails | **keep** — this is the anchor | 3 splits, 5 models, P1–P5 held |
| Placement-only is exactly 1.00 in 12/12 cells | **keep** | the strongest control in the programme |
| Displacement follows the named candidate | **keep, but conditional** — see §3 | five models, unexplored alternative: interface artifact |
| Non-candidates do nothing, even with shared head noun | **keep** | five models, 1.000 everywhere |
| `C_sep` explains policy separation | **withdraw** | refuted 5/5, sign inconsistent, bank-type confound |
| Binary→ternary composition | **withdraw as a designed test**; keep as a failure to explain | the design conflated candidate count with relational arity (Review 2, §3.5) |
| Mechanism | **suspend** | three interventions, none passed a selectivity control |
| Checkpoint dependence | **demote from conclusion to phenomenon** | unexplained; Review 2 gives a candidate explanation (mixing of retrieval mechanisms) |

## 3. The first thing to test is not the new theory — it is whether our main result survives
## the scoring interface

Both reviews flag this, and it is the cheapest decisive experiment in the whole programme.

Every result in this project scores **four pre-specified candidate strings** and takes the
argmax. A location that is not in that set cannot win. So "a non-candidate does nothing" is
partly true by construction: it was never scored. The destination-capture result is stronger
(the named candidate is in the set and wins), but the account "competition is confined to the
candidate set" is partly an artefact of the interface.

**P0: free-generation check.** For the same prompts, let the model generate and parse the
answer, then compare with the suffix-scored winner. Already built as
`scripts/acl2027_generation_sentinel.py`; it has never run because the panel weights are
missing.

Three outcomes and what each means:

| Outcome | Consequence |
|---|---|
| Generation agrees with the scorer (≥0.80) | the candidate-set results are about the model, not the interface; the programme continues as planned |
| Generation agrees but answers off-set locations | the interface was restricting answers; the competition claim narrows to "among scored candidates" |
| Generation disagrees systematically | every arbitration number in the project is interface-specific and must be labelled as such |

This is a precondition for everything below. It costs one GPU run.

### P0 outcome (Qwen3-8B, 2026-12-11)

Run completed on the nearest checkpoint. Same prompts, both read-outs in one forward pass:

| Cell | generation acc. | suffix acc. | agreement |
|---|---|---|---|
| placement only | 1.000 | 1.000 | 1.000 |
| placement + move | 0.308 | 0.508 | 0.733 |
| full record | 0.367 | 0.608 | 0.575 |

All 360 generations mapped to a candidate; no echo, no gibberish. When the two read-outs
disagree they do so one-sidedly: generation answers `reality` where the suffix scorer answers
the belief candidate, 28 versus 4 on placement+move.

**What this settles.** The phenomenon is not manufactured by the closed candidate set — at
baseline the two interfaces agree perfectly, and where the effect lives free generation is
*more* displaced, not less. The competition account survives the check.

**What it does not settle.** Under R4's 0.80 threshold, agreement of 0.575–0.733 means every
suffix-scored ToM magnitude is readout-specific. The paper must report generation as the
primary number for this arm, or report both with the difference stated. Practically, Qwen3-8B
on placement+move is 0.31 by generation, not 0.51 by suffix scoring.

**Still open.** Whether free generation also follows the *named* candidate in the
destination conditions is the direct test of the central claim; the suffix read-out there is
0.475 / 0.575 with `reality` at 0.000. That variant is recorded in
`scripts/acl2027_p0_destination.py`.

## 4. The new research question

Not: *can LLMs reason about other minds?*
Not: *can an instruction make them apply the licence relation?*

But: **when multiple relational programs produce the same answer, how does the model decide
which program to run, and can we change what it learns from an example so that it learns the
program rather than the answer?**

Two mechanisms are distinguishable and both are testable with our generator:

- **address misbinding** — the model binds the query to the wrong (agent, object, event)
  address, retrieves a correct value from the wrong place;
- **retrieval error after correct binding** — the address is right, the value fetched is
  wrong.

Our destination result is evidence for the first: the answer tracks *which* candidate the
move sentence names, not the licensed relation.

## 5. Theory: relational binding before reasoning

A model computes, on our record:

```
G = Construct(x)          structure from the text: entities, events, observations
r = Bind(G, q)            the relation path the query asks for
y = Execute(G, r)         the answer
```

Failures can occur at any stage and are currently indistinguishable in our data. The
programme's next theoretical contribution is to **separate them**, not to add another
pipeline stage.

This is not a claim that the transformer contains three modules. It is a decomposition of the
task that our generator can manipulate independently, which is what makes it falsifiable.

## 6. Method: counterfactual relational teaching, and why it replaces `C_sep`

`C_sep` asked: how many rival *policies* does a demonstration bank eliminate? It failed
because it is a scalar over rivals, computed from annotations, and blind to which rival the
model actually confuses.

The replacement, from Review 2, is program-level and query-dependent. For a world `w`, query
`q`, and a set of semantically valid transformations `T`:

```
sigma_T(h) = ( h(t(w), q) )_{t in T}        execution signature of program h
V_q(T)     = { h : sigma_T(h) = sigma_T(h*) }   rivals indistinguishable under T
```

Choose demonstrations that maximise discrimination of the rivals the model actually uses —
where the weights come from an independent diagnostic, never from the test result.

**What must be true for this to be a contribution.** CRT must beat (a) random demonstrations,
(b) surface/semantic-similarity demonstrations, (c) structural-coverage demonstrations, and
(d) randomly sampled counterfactual demonstrations, at equal demonstration count and token
budget. If it only beats random, it is a rebranding of counterfactual augmentation, and the
reviewers will say so. That is the go/no-go.

**What it inherits from our own results.** A1 passed for three of four models: consistent
demonstrations beat shuffled and irrelevant ones. CRT is the sharpened version of that
finding — it asks not whether demonstrations are *consistent* but whether they *separate the
programs the model confuses*.

## 7. Pilot design, in order, with stop conditions

| # | Pilot | Rows | Decides | Stop condition |
|---|---|---|---|---|
| P0 | Generation vs suffix scoring | ~360 per model | is the interface driving the result | if generation is unimplementable on the panel, suspend the competition claim |
| P1 | Alias/de-alias pairs | ~200 pairs | do two records with the same answer but different evidence structure diverge under a new event | if no divergence at matched complexity, the epistemic-state route dies |
| P2 | Demonstration selection: random / similarity / coverage / random-counterfactual / CRT | 5 arms × 8 shots × 100 worlds | does program discrimination beat the alternatives | if CRT ≤ coverage or ≤ random-counterfactual, pivot to representation"
| P3 | Relational complexity: arity, composition depth, branching, independently | ~600 | does failure track relational structure rather than candidate count | if only candidate count matters, our B1 result is about counting, not composition |
| P4 | Cross-domain transfer: social → linguistic → relational | 3 domains | does one learning principle transfer | if transfer is null, the paper is a single-domain method |

P1 is where the two reviews overlap most: the aliasing construction is the same object as
the counterfactual transformation set. If P1 fails, neither the epistemic-state theory nor
CRT has a target.

### P1 outcome so far (Qwen3-8B, suffix read-out)

Six conditions, 120 worlds each; $p(\text{belief})$ is the share of worlds whose winner is the
queried agent's location.

| Condition | p(belief) |
|---|---|
| direct · none | 1.000 |
| direct · retract | 1.000 |
| direct · confirm | 1.000 |
| testimony · none | 1.000 |
| **testimony · retract** | **1.000** |
| testimony · confirm | 1.000 |

The pre-registered premise (P-A1) holds, the decisive contrast (P-A2) fails, and the
aliasing null (P-A4) is triggered. **But the null is partly forced by the interface**: a
closed four-candidate set offers no way to answer "she has no belief", so a model that
tracks evidential grounds has nowhere to express it. P0 taught exactly this lesson, so P1
cannot be read on the suffix channel alone.

The generation variant (`scripts/acl2027_p1_aliasing_gen.py`) adds the category the scorer
cannot represent — an abstention / uncertainty answer — and is the read-out that decides
the question.

**Its result confirmed the diagnosis rather than the hypothesis.** All 720 generations
mapped to a candidate; abstention rate 0.000 in every condition, p(belief) = 1.000. With only
one location named in the record, free generation does not express uncertainty either — the
task was trivial, not the model aliased.

**P1b** (`scripts/acl2027_p1b_aliasing.py`) therefore rebuilds the probe with a competitor
present in every condition: the belief location and a reality location moved to while the
queried agent is away. The belief answer is now a real choice, and the retraction condition
can move it. Token length: direct 79.1 versus testimony 90.9 (+14.9%), just inside the 15%
guard, so the evidence contrast is reported with its length.

Known confound, already noted before the run: in `testimony` the other agent is the
syntactic subject, so evidence basis and agent prominence vary together. If P1b shows a
difference, an anonymous-source condition ("Q was told that…") is required to separate them.


### P2 finding before any model ran: the policy space saturates

The demonstration-selection arms were built and checked for distinctness before scoring, and
failed it. With the six answer-level policies used throughout the programme
(`queried_belief`, `reality`, `other_agent`, `first`, `last`, `majority`), a single
demonstration that names three candidates eliminates every rival at once. Greedy coverage and
greedy weighted coverage therefore select the same demonstrations: 0 of 60 test worlds
differ, both at 8 shots and at 2 shots.

This is not a bug in the builder; it is a statement about the hypothesis space. If a
hypothesis can be refuted by one example, example selection has nothing to optimise, and the
CRT-versus-coverage contrast is empty by construction.

**The fix is the one the second review implies**: policies must be *topology-conditional* —
"answer reality when the other-agent sentence is present", "answer the first-mentioned
location when there is no object sentence" — because such a policy survives any demonstration
of a different topology and can only be eliminated by a demonstration that instantiates it.
That makes 4 topologies × 5 rival roles = 20 policies, and a demonstration covers one
topology, so eight demonstrations can no longer eliminate everything at once.

P2 is therefore **not scored** in its current form. The conditional-policy family is the
next build, and it changes the experiment from "does CRT beat coverage" to "does selection by
topology-matched elimination beat selection by coverage", which is a sharper question and
one our corpus can actually answer.

**Resolution (2026-12-12).** The conditional family was built. It does not fully fix the
problem at 8 shots: because four demonstrations of the four topologies cover the whole space,
weighted elimination again reached 1.000 in both selection arms, and the arms differed only in
corpus position. But the family makes the saturation *measurable*, which it was not before.
Coverage as a function of shot count:

| k | greedy (policy frac) | similar | random | greedy (weighted) | similar | random |
|---|---|---|---|---|---|---|
| 1 | 0.15 | 0.15 | 0.10 | 0.25 | 0.25 | 0.10 |
| 2 | 0.30 | 0.15 | 0.15 | 0.54 | 0.25 | 0.25 |
| 3 | 0.45 | 0.15 | 0.15 | 0.81 | 0.25 | 0.25 |
| 4 | 0.60 | 0.15 | 0.15 | 1.00 | 0.25 | 0.25 |

The experiment is now built at `k = 3` — the largest shot count at which no arm is saturated and
selection is maximally separated from its controls (0.81 versus 0.25 weighted). All five arms
produce distinct prompts for 45 of 60 test worlds and 4 distinct prompts for the remaining 15
(where `coverage` and `crt` pick the same worlds). That 15-world overlap is itself informative:
on a quarter of the test worlds the model's own error profile does not change which
demonstrations are diagnostically optimal.

This is a protocol change made before any P2 scoring run; no P2 scores exist. The weight profile
is concentrated (8 of 20 policies non-zero, `reality` 0.10-0.15, `other_agent` 0.07-0.15,
`last_mentioned` 0.02-0.09, `first_mentioned` and `majority_mention` at zero), so the weighted
arm is *not* a disguised uniform arm — it is the model's actual confusion structure, measured on
a split disjoint from the test items.


### P2 outcome: the lever is real but there is nothing to choose

The corrected build (distinct demonstration worlds, instruction stated once, counterfactual
arm only where the shown answer exists in the record) scores:

| arm | accuracy |
|---|---|
| random | 1.000 |
| similar | 1.000 |
| coverage | 1.000 |
| cf_random | 0.167 |
| crt | 1.000 |

against a zero-shot validation baseline of 0.350.

Two things follow. First, demonstrations transmit the answer source faithfully: a
counterfactual demonstration lands at 0.167, *below* showing nothing at all. Second, there is no
selection gradient — three demonstrations of the correct answer saturate at 60/60 whether they
are random, topology-matched, coverage-maximising, or targeted at the model's own error
policies.

**CRT is dropped.** The pre-registered rule fired on exactly this combination. "Choose better
demonstrations" is not an available lever, and the hypothesis that a program-discriminating
demonstration set would teach relational structure rather than the answer receives no support.

An earlier scored run returned 1.000 across all four correct arms and 0.717 for the
counterfactual. That run had three construction defects — one demonstration world reused across
three cells, the instruction line repeated before every example, and a counterfactual answer
absent from its own record — and the 0.717 *above* baseline is the clearest sign it was not
doing what the arms claimed. The audit is recorded in the protocol; the defective run is retained
at `results/acl2027/p2_demonstrations_20261211/` and is not used anywhere.

The residual reading: the demonstration effect and the candidate-set failure are one phenomenon.
The model adopts whichever location the context puts in the answer slot, which is what P3b
measures from the other direction.

### P1d: the neutral control fails, and the residual is a reversed dissociation

| Condition | p(belief) | tokens |
|---|---|---|
| direct · none | 0.950 | 80.3 |
| direct · **neutral** | **0.842** | 93.8 |
| direct · retract | 0.717 | 92.8 |
| direct · confirm | 0.858 | 91.8 |
| testimony · none | 1.000 | 83.0 |
| testimony · **neutral** | **1.000** | 96.4 |
| testimony · retract | 0.983 | 95.4 |
| testimony · confirm | 0.992 | 94.4 |

**The pre-registered manipulation check fails.** A length-matched, content-free sentence
lowers the direct arm from 0.950 to 0.842, so part of every earlier drop was insertion, not
content. Under the stop rule written before the run, the P1 line pauses.

**What survives, and it is not the hypothesis.** Within the matched-length band the
retraction still costs 0.125 in direct (0.842 → 0.717) while costing 0.017 in testimony
(1.000 → 0.983). That is a dissociation in the wrong direction: the model revises the
queried agent's belief when she witnessed the placement herself — where O's statement is not
her ground — and does not revise when testimony was the only ground. Evidential revision is
applied to the wrong agent-relative basis.

This is worth one further iteration only if the insertion confound is removed structurally:
hold record length constant by *replacing* a filler sentence rather than appending an event
sentence, so none/neutral/retract/confirm all have identical length. Otherwise the P1 line
is paused and the effort moves to P3.


### P1e: constant length closes the line

| Condition | p(belief) | tokens |
|---|---|---|
| direct · none | 0.842 | 93.8 |
| direct · neutral | 0.792 | 93.8 |
| direct · retract | 0.717 | 92.8 |
| direct · confirm | 0.708 | 92.8 |
| testimony · none | 1.000 | 96.4 |
| testimony · neutral | 0.992 | 96.4 |
| testimony · retract | 0.983 | 95.4 |
| testimony · confirm | 0.983 | 95.4 |

Pre-registered rule: real result iff `direct·neutral − direct·retract ≥ 0.10` **and**
`testimony·neutral ≈ testimony·retract`. Observed: 0.075 and 0.009. The first fails.

Two further observations make the content reading weaker, not stronger: in the direct arm
`confirm` (0.708) is as low as `retract` (0.717), so polarity is irrelevant; and `direct·none`
already sits 0.158 below `testimony·none` before any event. The direct arm is globally more
fragile, and the event sentence's content does not survive the length control.

**P1 is closed.** Four constructions (P1, P1b, P1c, P1d, P1e) each failed at the manipulation
level, and the last one failed the pre-registered threshold by 0.025. The effort moves to P3.

### P3 and P3b: composition depth survived its own confound

P3 varied chain depth (1/2/3 unobserved moves) with the candidate set fixed at four. `p(belief)`
fell 0.692 -> 0.567 -> 0.492, which met the pre-registered threshold, but depth was perfectly
collinear with two other things: the number of distinct locations named (2/3/4) and prompt
length (82.3/103.1/124.0 tokens, exactly +20.8 per move sentence). The nested-versus-belief
contrast failed its criterion (0.034/0.084/0.100 against "at least 0.10 at each depth"), so the
pre-registered rule denied a depth claim.

The winner decomposition, however, pointed at a test. The "answer the current location" policy
ran at 0.338 pooled with no depth trend, and the whole decline was carried by *superseded*
locations entering the candidate set (0.000 / 0.167 / 0.250).

P3b held both confounds fixed — four named locations and 125.2/124.6/124.0 tokens in every
condition — by replacing one directory mention with one move sentence at each step. Results:

| condition | p(belief) | p(current) | p(passed) | p(mention) |
|---|---|---|---|---|
| d1m2 | 0.775 | 0.208 | 0.000 | 0.017 |
| d2m1 | 0.575 | 0.342 | 0.075 | 0.008 |
| d3 | 0.492 | 0.342 | 0.167 | 0.000 |

The `d3` anchor reproduces P3's depth-3 condition to three decimals. P3b-1 (depth effect >= 0.10)
and P3b-2 (mentions inert, <= 0.05) both hold; P3b-3 (current-state rate constant) fails, because
`p(current)` is 0.208 with one move and 0.342-0.400 from two moves on.

**Depth is real, and the mechanism is a step.** The first move does two things at once: it
switches the current-location policy on (+0.134) and creates one superseded candidate (+0.075).
Each further move adds only a superseded candidate, at about +0.09 per location, while a location
named by a non-move directory entry adds nothing. The gap between knowing that moves happen and
knowing a chain of moves is the large one; depth inside the chain is a slow linear term.

This changes what B1 can be said to have failed at. B1 varied the number of sources, and the
programme read its failure as a composition problem. P3b says composition is not the primitive:
what the model loses is the *number of vacated locations it must hold*, and one move already
costs most of the loss. The paper statement should be about how many places a checkpoint can
track, not about how many relations it can compose.

Two limits to state with it: one checkpoint (Qwen3-8B) and one corpus, so
`claim_eligible: false`; and the design cannot separate "move sentence" from "sentence whose
subject is the queried agent", because the corpus always gives the move sentence the moving
agent as subject.

### P4: domain transfer fails, and the failure is more informative than the hypothesis

Three structurally identical frames — an agent, an overnight archive, a signed manifest — with the
same four candidates and the same scoring contract. Within-frame conflict effect
`p(recorded | update) − p(recorded | no_update)`:

| domain | Δ |
|---|---|
| social | −0.083 |
| snapshot | −0.817 |
| contract | −0.067 |

The two *non-agent* frames land at opposite extremes of each other (0.058 versus 0.933 recorded
accuracy), at near-identical length (104.5 versus 105.5 tokens). The social frame sits between
them and is among the least affected, which is the reverse of the prediction that a
belief-holding observer would be the fragile one.

The transfer hypothesis is therefore rejected. But the outcome separates two things that the
programme had been conflating:

- **Structure is relational and stable.** Which role is *eligible* to capture the answer does not
  change across frames. `associate` and `label` sit at or below 0.008 in both non-agent frames,
  and the loss goes to `current` wherever there is a loss. P3b's non-move null holds outside the
  social frame.
- **Rate is lexical and unstable.** How much displacement occurs moves by 0.75 across wordings
  that differ in nothing but surface form.

## 6bis. Mechanism statement

Assembled from candidate-destination, noun-overlap, position-role, P2, P3b and P4. This is what
the programme can currently say, and the sentence in which each clause depends on which probe is
named.

**Eligibility is conferred by naming, and only by naming in a move.** A location can win only if
a sentence presents it as a place the object occupies because of a move. A destination that is
never named wins 0.000 of the time (candidate-destination). A location named only by a directory
entry, a label, an association or a transit-point listing wins at most 0.017 (P3b) and 0.008 in
both non-agent frames (P4). Lexical overlap with the destination — including a shared head noun —
is not sufficient (noun-overlap). Each additional move-named location adds about 0.09 to the
candidate mass (P3b).

**Within the eligible set, the winner is not the answer.** It is set by recency of mention and by
which sentence type names the candidate, and the mixture is a property of the checkpoint rather
than of the task: Qwen2.5-7B follows position (last-named wins 0.49–0.74), Qwen3-8B and
Llama-3.2-3B follow sentence type (the move sentence wins even when first), Mistral and Phi do not
displace enough to be identified (position-role).

**The magnitude is a lexical fact, not a model property, and the question is the largest lever.**
P4: the same relational structure yields 0.067 to 0.817 of displacement across three rewordings.
P5: within one fixed record, paraphrasing four sentence slots one at a time gives spreads of 0.650
(question), 0.292 (move), 0.266 (absence), 0.117 (placement). The question — which names no
location and was held fixed as apparatus throughout the programme — moves the answer more than
twice as far as the move sentence. "Where does X think it is" gives 0.692; "where would X say it
is" gives 0.175; "what does X believe" gives 0.825, on identical records.

The eligibility account's quantitative prediction — that the move sentence drives the rate, because
it is the sentence that confers candidacy — is **refuted**. What survives is its qualitative half:
across all thirteen P5 rewritings the answer is either the recorded location or the current one,
never the association or the label. Structure holds; rate does not; and the rate is set mostly by
how the question is asked.

**Demonstrations do not reach the eligibility rule.** Three demonstrations of the correct answer
saturate accuracy regardless of which worlds are chosen, and a counterfactual demonstration drops
below the no-demonstration baseline (0.167 versus 0.350). The model adopts the location the
context puts in the answer slot; it does not learn a rule about which slot to fill (P2).

**What this rules out.** It is not a failure to represent beliefs: the same eligibility structure
appears with observers that cannot have beliefs. It is not a general relational-binding failure:
the two non-agent frames disagree maximally with each other. And it is not a scoring artefact: the
effect is larger under free generation than under the suffix contract (P0).

The residual, honest formulation: **the model treats a location's candidacy as something the text
confers, and it can be conferred by a single move sentence. What varies enormously is how often
the conferred candidate displaces the correct one — and that varies with wording, not with
reasoning.**

## 8. Contracts the new plan collides with

Two constraints in the current contract cannot be quietly dropped.

1. **Inference only.** `acl2027_workspace/behavioral_mainline_contract_20261122.json` forbids
   pretraining, continued pretraining, SFT, DPO, LoRA, weight editing and optimizer steps.
   CRT **v1 (demonstration selection)** is inference-only and legal. CRT **v2 (relational
   contrastive training)** is not legal under this contract. Adopting v2 means writing a new
   contract and saying so explicitly; it cannot be smuggled in as "fine-tuning a small
   adapter".
2. **No fabricated authorization.** Any claim-eligible run still needs a real external
   timestamp. None of the pilots above produces one. They are exploratory
   (`real_data_exploratory_pilot`) and must be labelled as such.

## 9. Asset map: what the existing work becomes

| Existing asset | Role in the new plan |
|---|---|
| 360-world generator, 3 splits | unchanged; the substrate for P1–P4 |
| Lattice and per-cell decomposition | the P0 baseline and the placement-only control |
| Move / overlap / destination probes | P0's stimulus set and the address-misbinding evidence |
| Position-role probe | the mixed position/role result that motivates the program account |
| Voice, syntax–semantics, multifactorial, form×dest sets | the robustness layer; also the P3 material for surface-form control |
| Mainline A banks and A1/C1 | prior for CRT: consistent beats shuffled, so the demonstration channel exists |
| Mainline B banks | P3's arity manipulation, redesigned so arity varies independently of candidate count |
| `C_sep` code | retained as the documented failed predecessor, cited as such |
| Mechanism scripts | parked; no new intervention until P0–P3 produce a target |

## 10. Eight weeks

| Week | Work | Output |
|---|---|---|
| 1 | P0 on every checkpoint with weights; relabel every result as interface-conditional or not | a one-page verdict on whether the competition claim survives |
| 2 | P1 construction: alias/de-alias pairs with matched complexity, four transformation types | 200-pair pilot set + pre-registration |
| 3 | P1 run and analysis | does evidence structure matter at equal answer |
| 4–5 | P2 five-arm demonstration experiment, inference only | CRT's first go/no-go |
| 6 | P3 relational-complexity grid | arity vs count vs depth |
| 7 | P4 transfer, two domains minimum | transfer result |
| 8 | Decide the paper's spine from results; rewrite introduction and contribution | go/no-go memo |

## 11. Paper shapes, conditional on results

| If | Then the paper is |
|---|---|
| P0 holds, P1 shows aliasing, P2 shows CRT > controls | *Learning Relations, Not Answers*: correct answers conceal relational ambiguity; program-discriminating demonstrations improve generalisation to unseen compositions. The strongest option. |
| P0 holds, P1 shows aliasing, P2 fails | *Same Answer, Different Programs*: a measurement paper on relational ambiguity, with CRT reported as a negative result. Still publishable at a main track; not oral. |
| P0 shows interface dependence | *What the Scoring Interface Decides*: a methodological paper arguing that candidate-set evaluation manufactures arbitration results. Honest, useful, and much narrower. |
| P1 fails | the epistemic-state route dies; pivot to representation-induced computational cost (Review 2, route B), which our LP4FM line already supports |

## 12. What we do not do

- We do not adopt the epistemic-state framework (GESL) as the paper's method without P1. It
  is a good theory with no evidence yet in our data, and Review 1 itself says the risk is
  that it collapses into "belief revision with new notation".
- We do not run more mechanism interventions to chase the three failures. They failed their
  controls; the next one needs a target that P0–P3 produces.
- We do not describe checkpoint dependence as a result. It is an unexplained phenomenon, and
  the plan's job is to replace it with a prediction.
- We do not treat the two 2026 preprints cited by the review as established facts about our
  setting. They are neighbours, not premises.

## 12bis. Error bars, and what they do not cover

`scripts/acl2027_contrast_cis.py` -> `results/acl2027/contrast_cis_20261216.json`. Paired
world-cluster bootstrap, 4,000 resamples, the same world contributing to both sides of each contrast.

| contrast | A | B | difference | 95% CI |
|---|---|---|---|---|
| P3b depth d1m2 -> d3 | 0.775 | 0.492 | −0.283 | [−0.367, −0.200] |
| P6 access isolated | 0.792 | 0.550 | −0.242 | [−0.383, −0.100] |
| P7 report vs directory | 0.308 | 0.483 | +0.175 | [+0.092, +0.258] |
| P10 L4 vs L0 | 0.825 | 0.550 | −0.275 | [−0.358, −0.200] |
| P11 doc vs none | 0.825 | 0.550 | −0.275 | [−0.358, −0.200] |
| P12 access, dialogue | 1.000 | 0.417 | −0.583 | [−0.675, −0.492] |
| P2 crt vs cf_random | 1.000 | 0.167 | −0.833 | [−0.917, −0.733] |

Every interval excludes zero. P10 and P11 give byte-identical figures because their cells are the
same construction — P11's `doc` is P10's `L4` and P11's `none` is P10's `L0` — so this doubles as an
independent-build consistency check.

**These are lower bounds on the real uncertainty.** They resample worlds, which is the sampling
error at fixed wording. P14 showed that changing one lexical item in the question moves the central
access contrast by 0.30 with non-overlapping intervals — fifty times the width of the narrowest
interval here. So each number above is precise *for its phrasing* and says nothing about the
phrasing distribution. Any claim built on them is a within-wording claim.

## 13. Probe ledger

Every probe run under this programme, with its status and the one thing it settled. All rows are
`real_data_exploratory_pilot`, `claim_eligible: false`. "Settled" means the probe's own
pre-registered criterion was applied to its own output; it does not mean claim-eligible.

| probe | set | models | status | settled |
|---|---|---|---|---|
| mainline A | factorial lattice, 29 prompts/world | 5 | scored | arbitration fails on 3 of 5 splits; per-cell decomposition |
| mainline B | composition | 5 | scored | composition refuted; later re-read by P3b |
| `C_sep` | policy separation coverage | 5 | refuted | separation coverage does not predict accuracy |
| move probe | move vs report sentences | 5 | scored | move sentence sets the answer |
| mask probe | instruction mask | 5 | refuted except Qwen3-8B | one checkpoint is instruction-sensitive |
| noun-overlap | shared head noun control | 5 | H2 refuted | the non-candidate null survives lexical overlap |
| candidate-destination | destination named or not | 5 | scored | `reality` = 0.000 when not named; destination capture |
| position-role | order × sentence type | 5 | **mixed, checkpoint-dependent** | Qwen2.5 positional; Qwen3/Llama syntactic; small models unidentifiable |
| voice | active/passive across P/M/O/T | 5 | scored | voice is not a lever |
| form-dest | CFG/IXG-style forms | 5 | scored | grammatical form does not change the candidate set |
| syntax-semantics | grammatical-but-meaningless vs meaningful-but-ungrammatical | 5 | scored | syntax and semantics dissociate in this task |
| multifactorial | joint factor screen | 5 | scored | none of the surface factors survive jointly |
| P0 generation | greedy 16-token decode vs suffix argmax | 1 | scored | effect is **stronger** under generation; agreement 0.575–0.758 < 0.80 |
| P0 destination | destination capture in generation | 1 | scored | replicate of candidate-destination under free generation |
| P1 aliasing (a–e) | evidence × event, constant length | 1 | **closed** | four constructions failed at the manipulation level; last one off by 0.025 |
| P2 demonstrations (v2) | 5 selection arms, 3 shots | 1 | **scored, CRT dropped** | no selection gradient; counterfactual arm below no-demonstration baseline |
| P3 complexity | depth × question order | 1 | scored, confounded | depth confounded with location count and length |
| P3b exposure | depth with both confounds fixed | 1 | **scored, depth is real** | step, not gradient: first move costs 0.200, each further one ~0.09 |
| P4 domain transfer | social / snapshot / contract | 1 | **scored, transfer rejected** | the two non-agent frames differ maximally from each other; structure is relational, rate is lexical |
| P5 wording | 13 one-slot paraphrases | 1 | **scored, rate lever is the question** | spreads 0.650 Q / 0.292 M / 0.266 T / 0.117 P; loss always to `current`; move-sentence prediction refuted |
| P6 access reversal | observed vs not-observed, correct answer on both sides | 1 | **scored, arbitration survives, sharper** | model answers moved-to 0.792 when the agent watched; a competing sentence removes 0.509 of that; failure is a default under competition, not unread access |
| P7 competitor language | access x {none, report, directory, label}, role fixed | 1 | **scored, P6's effect split in two** | dilution ≈0.30 (language-blind) + licence competition ≈0.19; `report` pulls toward the belief register in both directions |
| P8 length | content x {short,mid,long} x access | 1 | **scored, confound bounded not eliminated** | licence contrast stable to 0.017 over a content-preserving 6-token manipulation; neutral filler costs 0.209 in the not_observed direction only, i.e. length acts as candidate mass |
| P9 additivity | moves x competitor x length x access | 1 | **scored, additive but not one quantity** | residuals <=0.09 (additive); token r2 0.42-0.47 (not one currency); move effect -0.154 vs +0.004 by direction; competitor -0.133/-0.283; length ~0 |
| P10 length slope | 5 cumulative location-free trailers x access | 1 | **scored, length is a register pull** | +0.275 / +0.284 shift toward the placement location, identical in both directions; slope ~0.006/token; P7's confound quantified at 6% of its effect |
| P11 filler domain | doc / weather / object / abstract at matched length x access | 1 | **scored, the pull is eventive** | eventive +0.250/+0.267 vs descriptive +0.058/+0.092 at identical tokens; not documentation priming (weather ~ doc), not object salience; length is NOT a global confound |
| P12 dialogue sentiment | sentiment revision across turns, same four-role structure | 1 | **scored, partial transfer** | access reversal transfers (0.99 vs 0.35) and the non-candidate null transfers (<=0.033); the competitor effect and the prose effect do NOT, and the prose effect reverses sign |
| P13 phrasing x access | access reversal under 4 interrogatives | 1 | **scored, accuracy inverts, belief shift does not** | delta accuracy -0.317 to +0.784 (one inversion); delta belief rate -0.084 to -0.383, negative under all four; phrasing prior spans 0.692 and is larger than the access term |
| P14 question kind | 6 fresh interrogatives, mental vs behavioural x access | 1 | **scored, hypothesis refuted** | groups overlap (`report` behavioural -0.217 is the largest); fourfold spread stays unexplained; among priors >=0.25 all six access terms are negative (-0.058 to -0.217); below prior ~0.20 the term is floor-bounded |
| P15 licence x phrasing | report vs directory under 4 interrogatives, observed only | 1 | **scored, decomposition withdrawn, pooled effect survives** | contrast -0.175 / -0.175 / 0.000 / +0.034 (sign flips); report vs none -0.484 / -0.525 / -0.258 / -0.375 (all negative, range 0.267) |
| P16 asymmetry x phrasing | competitor cost in both directions under 4 interrogatives | 1 | **scored, sign reversal across direction** | observed cost -0.484/-0.525/-0.258/-0.375 (replicates P15 exactly); not_observed +0.125/+0.400/-0.125/-0.034; asymmetry negative 4/4, range 0.792; headroom runs opposite in 3/4 |

**What is currently load-bearing for the paper.** Four results, in order of strength: the
candidate-set failure and its exact shape (P3b, P4) including the non-move null; the fact that it
is not an artefact of the scoring interface (P0, stronger under generation); the
checkpoint-dependence of the position-versus-role rule, which forbids a one-rule statement; and
the frame-dependence of the *magnitude*, which forbids reporting any effect size as a property of
a checkpoint. The last one is the largest effect in the programme and the least flattering: it
says our own numbers are partly lexical.

**What is not available.** Any claim that demonstrations can be chosen to teach relational
structure (P2); any claim about epistemic states under the constant-length control (P1, closed);
any claim that composition depth per se is the axis (P3b re-describes it as the number of
vacated locations).

**Known blockers.** The frozen panel's four checkpoints were deleted from disk and cannot be
re-downloaded from inside this session; every result dated 2026-12-12 or later is a single-model
result. The workspace has no usable git history (`.git` is an empty directory), so nothing in
this ledger is versioned.

### Error bars: every headline contrast survives its own noise, and that is not the same as robustness

`results/acl2027/contrast_cis_20261216.json`, produced by `scripts/acl2027_contrast_cis.py`. Paired
world-cluster bootstrap, 4,000 resamples, same world contributing to both cells.

| contrast | A | B | difference | 95% CI |
|---|---|---|---|---|
| P3b depth d1m2 → d3 (belief question) | 0.775 | 0.492 | −0.283 | [−0.367, −0.200] |
| P6 access, isolated | 0.792 | 0.550 | −0.242 | [−0.383, −0.100] |
| P7 report vs directory, observed | 0.308 | 0.483 | +0.175 | [+0.092, +0.258] |
| P10 L4 vs L0, not_observed | 0.825 | 0.550 | −0.275 | [−0.358, −0.200] |
| P11 eventive vs none, not_observed | 0.825 | 0.550 | −0.275 | [−0.358, −0.200] |
| P12 access, dialogue, clean cell | 1.000 | 0.417 | −0.583 | [−0.675, −0.492] |
| P2 crt vs cf_random | 1.000 | 0.167 | −0.833 | [−0.917, −0.733] |

**All seven exclude zero.** The smallest is P7's +0.175 with a lower bound of +0.092.

P10 and P11 return identical intervals because P11's `doc` filler is literally P10's four trailers.
They are the same construction measured twice, and the agreement to three decimals is a consistency
check that passes.

**These intervals do not solve the phrasing problem and must not be presented as if they do.** They
quantify sampling noise under one wording each. P13 and P14 established that changing the
interrogative moves the central contrast by up to 0.30 with non-overlapping intervals. So every
effect above is reliably nonzero *under its own phrasing* and has an unknown position in the
distribution over phrasings. Statistical significance here is not phrasing robustness, and the two
must be reported separately: a sampling interval and a phrasing range.

The programme now has the second of those only for the access term (P13, P14). Producing a phrasing
range for the others would require re-running each probe under several interrogatives — the
straightforward next experiment, and the one that would let any of these numbers be quoted without
a caveat.

## 14. Claim status, with the two kinds of uncertainty separated

Two uncertainties now have to be reported apart. A **sampling interval** comes from resampling
worlds within one wording (`results/acl2027/contrast_cis_20261216.json`). A **phrasing status**
comes from re-running the same contrast under different interrogatives (P13, P14). The first is
small; the second is not, and having the first does not substitute for the second.

| claim | sampling interval | phrasing status | quotable? |
|---|---|---|---|
| Observing the move shifts the answer away from the placement location | P6: −0.242 [−0.383, −0.100] | negative under 10 of 10 measurable phrasings; magnitude −0.058 to −0.383, nothing predicts which | **sign only** |
| The moved-to location wins when it is not named as a candidate | P7: 0.000 vs 0.31, exact | not tested across phrasings | **direction only** |
| A location named only by a directory entry does not capture | P3b: ≤ 0.017; P12: ≤ 0.033 | not tested across phrasings | **yes, within the phrasings used** |
| A report-shaped competitor costs more than a directory-shaped one | P7: +0.175 [+0.092, +0.258] | **P15 blocked on GPU** | **not yet** |
| Chain depth costs accuracy, step-shaped | P3b: −0.283 [−0.367, −0.200] | not tested across phrasings | **within the phrasing used** |
| Added eventive prose pulls toward the earliest event | P11: −0.275 [−0.358, −0.200] | reversed in the dialogue domain (P12) | **spatial domain only** |
| The access/default skeleton transfers to dialogue | P12: −0.583 [−0.675, −0.492] | one phrasing | **yes, in that domain** |
| Demonstration selection has no gradient | P2: crt vs cf_random −0.833 [−0.917, −0.733] | one phrasing | **yes, as a negative** |

**The honest summary of where the programme is.** One claim is quotable with a sign and no magnitude:
observing the move moves the answer away from the placement location. Two are quotable as negatives
(non-candidate inertness; no demonstration gradient). The rest are conditional on a wording, and the
programme knows of no predictor that would let a reader transfer them.

**What is currently blocked.** P15 — the phrasing range for the licence contrast — cannot run: a
scoring process from an earlier crash is holding the GPU (13 GB of 16.6) and cannot be terminated
from inside the session. Until it is released, the licence contrast has a sampling interval and no
phrasing range, which is exactly the state P14 was in before its bootstrap addendum.

**What follows when the GPU frees.** P15 first, since it is built, pre-registered, and decides
whether P7's decomposition is quotable. Then the same treatment for the two directional claims above,
which currently have no phrasing status at all.
