# Why `C_sep` failed, and what to replace it with

**Date:** 2026-12-10
**Status:** literature survey and hypothesis note. No new measurement in this document.
**Trigger:** Gate A2 failed on all five checkpoints (four frozen, one post-freeze), with
inconsistent coefficient signs and near-zero within-bank-type correlation.

## 1. What any replacement must explain

| Observation | Source |
|---|---|
| Extraction is intact; arbitration fails | arbitration rates, 3 splits |
| Placement-only is exactly 1.00 in 12/12 cells | per-cell decomposition |
| A sentence naming **another candidate** displaces the answer; a non-candidate location does not | move probe |
| Adding the *licensing* sentence recovers little; for one model it hurts | per-cell, main effects |
| The size of the effect is a checkpoint property | across five checkpoints |
| Consistent demonstrations beat shuffled and irrelevant; the gap transfers to a held-out representation | A1, C1 |
| A scalar separation coverage predicts nothing | A2 |
| Composition fails; models fall back to the prior, copying the intermediate term second | B1 |
| An explicit licence instruction works only in the newer checkpoint (margin 0.525 vs 0.042) | direction probe |

A replacement hypothesis has to cover the cluster of mentions, the failure of scalar
coverage, the checkpoint ordering, and the instruction asymmetry. It does not have to
cover mechanism, which remains open.

## 2. Literature that bears on this

**2.1 In-context learning as Bayesian inference over latent tasks.**
Xie et al. (2022) model ICL as implicit Bayesian inference over a latent concept; Panwar
et al. (2023) put demonstrations through the same lens. The load-bearing prediction here is
that demonstrations update a *distribution over tasks/policies* rather than executing a
symbolic rule, so what matters is whether the demonstrated policy is a plausible concept
given the prior — not how many rival policies the demonstrations contradict. Our A1
(consistent beats shuffled and irrelevant, three of four models) and our A2 failure are
jointly consistent with this: consistency helps, coverage does not.

**2.2 Demonstrations as format and label cues.**
Min et al. (2022) show that randomising labels barely hurts on many tasks, while
Yoo et al. (2022) and Kossen et al. (2024) show that label correctness does matter in
settings where the label relation is learnable. This is the closest precedent for our A1
result: demonstration *content* can matter without the model computing the relation the
content specifies.

**2.3 Prior and format bias in prompting.**
Zhao et al. (2021) show that few-shot behaviour is dominated by a prior over labels induced
by the prompt format, and that calibration changes conclusions. Our B1 result — models
falling back to the queried-belief prior, and answering from it more often than from the
composed target — is a direct instance.

**2.4 Distraction by irrelevant context, and the role of lexical overlap.**
Shi et al. (2023) find that LLMs degrade when irrelevant context is added, and — the part
that matters here — that the degradation tracks *lexical overlap* between the distractor
and the original problem. This is the strongest single constraint on our move-probe
interpretation, and it exposes a confound in our own control (Section 3).

**2.5 Serial position.**
Liu et al. (2023) document strong position effects in long contexts. Our order effect
(Qwen +6.26 nats when rivals precede the target) is consistent, and position is already a
covariate in A2.

**2.6 Source monitoring.**
In cognitive science, source monitoring is the attribution of a retrieved content to the
source that produced it (Johnson, Hashtroudi & Lindsay, 1993). Our dissociation —
content retrieved correctly, source weighted wrongly — is the LLM analogue. The hypothesis
predicts that increasing source *distinctiveness* helps; the near-inert access sentence is
weak evidence against that version, unless distinctiveness is carried by something other
than an explicit statement.

**2.7 Cue competition and overshadowing.**
In associative learning, co-present cues compete for associative strength and a redundant
cue is overshadowed or blocked (Rescorla & Wagner, 1972; Kamin, 1969). The pattern we
observe — a second candidate reducing reliance on the first — is structurally the same.
The prediction that follows is that competition should be graded by the *predictive
validity* of each mention, which is exactly what a scalar coverage measure does not test.

**2.8 Composition as contraction.**
Domingos (2025) frames a rule as sum-plus-step over tensor indices; our B1 failure is a
model that performs the join and not the projection. This is a useful vocabulary, not
evidence, and we treat it as such.

## 3. The confound this survey exposes

In the move probe, the non-candidate control was `amber cabinet`, chosen to appear in no
world's candidate quadruple and in none of the 3,480 lattice prompts. The candidate
quadruples in that corpus are near-homogeneous per world (e.g. `cyan warehouse`,
`ivory warehouse`, `plum warehouse`, `teal warehouse`), so any phrase absent from all of
them has to differ in its **head noun** as well. The control therefore changes two things
at once: it is not a candidate, *and* it is lexically dissimilar.

Under Shi et al.'s finding, lexical overlap is not a nuisance here; it is a candidate
explanation for the entire displacement. Our current evidence cannot separate "a licensed
candidate enters the competition" from "a lexically overlapping location enters the
competition". That is a genuine limitation of the move probe, and it is structural rather
than careless.

## 4. Three replacement hypotheses, ranked

**H1 (prior shift).** Demonstrations only move a per-checkpoint prior over source types;
no policy is computed. Predicts that a model using only a 0-shot source-type prior
explains bank behaviour and that `C_sep` adds nothing. Consistent with A1 and A2, but it
has no account of mention-level competition inside a single cell.

**H2 (surface-form competition) — primary.** The answer is decided by a competition among
candidate *strings*. A candidate's pull is proportional to its prior strength plus its
lexical/representational overlap with the record's entity vocabulary. The licence relation
contributes approximately zero unless it is stated as an instruction, and even then only
in checkpoints that support it (Qwen3-8B).

H2 subsumes H1's prior term, explains the move-probe displacement, explains why a
lexically dissimilar non-candidate does nothing, and predicts the Qwen3 instruction
asymmetry (an instruction is the only manipulation that acts on the licence relation
rather than on surface evidence).

**H3 (source-monitoring failure).** Content is retrieved and the source is misattributed;
manipulations that increase source distinctiveness should help. Weakly supported: the
access sentence is inert, so distinctiveness would have to be carried by something other
than an explicit statement.

## 5. Decisive test for H2

One condition added to the existing move probe, 120 discovery worlds, same scoring
contract. The move sentence names a destination that is **not** a candidate but **shares
the world's head noun** (e.g. `amber warehouse` in a world whose candidates are
`cyan/ivory/plum/teal warehouse`). It is verified absent from that world's quadruple and
from all rendered prompts.

| Condition | Candidate | Shares head noun | Existing result (Qwen2.5) |
|---|---|---|---|
| A candidate | yes | yes | 0.150 |
| B no destination | — | — | 1.000 |
| C non-candidate, different noun (`amber cabinet`) | no | no | 1.000 |
| **D non-candidate, shared noun (new)** | no | yes | **?** |

**P-S1 (decisive).** If H2 holds, D collapses toward A (Qwen2.5 ≤ 0.40) and the "licensed
candidate" account is refuted: what matters is lexical overlap, not licensing.
**P-S2.** If the licensed-candidate account holds, D stays at 1.000 and H2 is refuted in
its strong form.
**P-S3.** A graded version across many non-candidate phrases should show displacement
increasing with token overlap with the record; this is the continuous form of the same
test.

This experiment is cheap (one condition, no new models), it corrects a real weakness in
our own probe, and either outcome is decisive.

## 6. Secondary test for H1 (no new scoring)

Fit a per-checkpoint distribution over source types from the 0-shot rows alone, then ask
whether that prior plus a global "consistent-demonstration" indicator predicts the
winner on every bank type as well as the full A2 model does. If it matches, the
demonstrations are doing prior shift and nothing more; if it falls short, some
demonstration-specific computation exists beyond the prior.

## 7. What this means for the paper

The negative result on `C_sep` is not a dead end. It removes a plausible-but-wrong
formalism and identifies the alternative that the data actually support — competition
among candidate strings, moderated by lexical overlap — with a decisive experiment that
can be run before submission. The honest status of the new hypothesis is *proposed and
testable*, not established.

---

## 8. Outcome (added after the test was run)

The decisive test in Section 5 was built and scored on all five checkpoints.

| Model | `std` (candidate) | `norec` | `other` (non-candidate) | `shared` (non-candidate, winning head noun) |
|---|---|---|---|---|
| Qwen2.5-7B | 0.150 | 1.000 | 1.000 | 1.000 |
| Llama-3.2-3B | 0.867 | 1.000 | 1.000 | 1.000 |
| Mistral-7B | 0.975 | 1.000 | 1.000 | 1.000 |
| Phi-3.5-mini | 1.000 | 1.000 | 1.000 | 1.000 |
| Qwen3-8B | 0.508 | 1.000 | 1.000 | 1.000 |

**H2 is refuted in its strong form.** A non-candidate location does not displace the
answer even when it shares the head noun of the candidate that wins. Lexical overlap is
not the driver.

What survives is narrower and better identified than what we had before the test: the
competition is confined to the **scored candidate set**. That claim now rests on a
controlled probe that holds lexical form fixed, rather than on the original move probe,
whose control changed two things at once.

One confound remains and is being tested separately: every condition so far names the
`reality` candidate, which is also the one that wins. `acl2027_candidate_destination_probe.py`
names `other_agent` or `object_distractor` instead and asks whether the winner moves to
the named candidate (competition over the candidate set) or stays on `reality` (an effect
specific to naming that string). Pre-registered in
`acl2027_candidate_destination_prereg_20261210.md`.

The literature survey stands regardless of that outcome: what it established is that the
field's two natural formalizations — separation coverage and composition — do not fit, and
that the data's own structure points at competition within a fixed candidate set.
