# FANToM terminology and novelty ledger

Audit date: 2026-10-08
Status: search-backed boundary decision; manuscript and submission package unchanged.

## Object being audited

The observable is a conditional same-character mismatch: among FANToM sets in
which a model answers the first-order `BeliefQ` correctly, how often does it
answer the joining character's `InfoAccessQ` incorrectly?  The analysis uses
paired A/B rotations, full conversations, and cluster bootstrap over
conversation IDs.

## Authoritative source findings

### FANToM already owns the broad phenomenon

Kim et al. (2023), *FANToM: A Benchmark for Stress-testing Machine Theory of
Mind in Interactions* ([arXiv:2310.15421](https://arxiv.org/abs/2310.15421)),
defines **illusory ToM** as situations in which a model answers some questions
correctly but fails on other questions requiring the same type of ToM
reasoning.  The paper explicitly says that its different question formats all
aim to determine “who is aware of the information.”

Its `All*` metric requires all six ToM question types in a set to be correct;
`All` excludes only the distributed free-response belief question.  The paper
also reports `All for Each Character` and a character answer-consistency metric.
The official implementation confirms these definitions in
`external/fantom-main/eval_fantom.py`: `All*` is a conjunction over all target
questions; `All for Each Character` pools belief, binary, and list-derived
judgments by character; `character_answer_consistency` checks whether binary
and list-derived answers agree for a character.

Therefore neither “cross-question ToM inconsistency” nor “same-character ToM
inconsistency” is a new phenomenon that this project may claim to introduce.

### The later precursor analysis is adjacent, not identical

Jung et al. (2024), *Perceptions to Beliefs: Exploring Precursory Inferences for
Theory of Mind in Large Language Models*
([arXiv:2407.06004](https://arxiv.org/abs/2407.06004)), annotates Percept-FANToM
and separates perception inference from perception-to-belief inference.  It
uses FANToM `set:ALL` for five question types and correlates model-level ToM
performance with precursor-task performance.  This is the closest identified
decomposition of access/perception and belief, but it does not report the
set-level estimand “access error conditional on a correct belief answer for the
same joining character,” nor the paired label-position robustness used here.

### Later methods mainly report aggregate task performance

Lin et al. (2024), *Constrained Reasoning Chains for Enhancing Theory-of-Mind in
Large Language Models* ([arXiv:2409.13490](https://arxiv.org/abs/2409.13490)),
targets consistency between ToM dimensions through a prompting method but does
not reproduce the conditional FANToM estimand.

Zhu et al. (2026), *PDDL-Mind: Large Language Models are Capable on Belief
Reasoning with Reliable State Tracking*
([arXiv:2604.17819](https://arxiv.org/abs/2604.17819)), reports aggregate FANToM
accessibility and answerability accuracy while testing an explicit state-
tracking intervention.  It supplies a relevant mechanism rival—unreliable
state tracking—but not a conditional same-character analysis.

Gong et al. (2026), *To Think or Not To Think, That is The Question for Large
Reasoning Models in Theory of Mind Tasks*
([arXiv:2602.10625](https://arxiv.org/abs/2602.10625)), describes FANToM as
targeting answers that violate underlying logical constraints, but evaluates
other ToM benchmarks for reasoning-budget and option-matching effects.  Its
option-matching result strengthens the need for our matched-interface control;
it does not establish that our observed mismatch survives such a control.

The arXiv search covered exact FANToM references, `illusory ToM`, ToM
consistency/coherence, belief and information access, and multi-question/joint
evaluation through 2026-10-08.  Semantic Scholar's FANToM citation-graph call
returned HTTP 429 during this audit, so this ledger does not claim an exhaustive
citation census.  The novelty decision below is deliberately narrow.

## Required terminology ledger

| Candidate phrase | Intended operational meaning | Closest established term | Representative sources | Relation | Decision | First-use wording |
|---|---|---|---|---|---|---|
| illusory ToM | Some questions correct while other questions requiring the same underlying ToM reasoning are wrong | illusory ToM | Kim et al. 2023 | same | established reuse | “FANToM calls such cross-question failures illusory ToM.” |
| same-character answer inconsistency | BeliefQ correct but joining character's InfoAccessQ wrong | illusory ToM; All for Each Character | Kim et al. 2023 | narrower | established with qualifier | “We condition FANToM's cross-question analysis on a correct first-order belief answer and the same character.” |
| conditional same-character error rate | Probability of target-character InfoAccessQ error given correct BeliefQ | conditional error decomposition | Kim et al. 2023; Jung et al. 2024 | neighboring | descriptive plain language | State the estimand explicitly; do not capitalize or coin a name. |
| belief--source consistency | Internal filename shorthand for the above | no adequate paper-facing match | repository only | neighboring | descriptive plain language | Do not use as a claimed community construct. |

## Novelty decision

The broad phenomenon is **not novel**: FANToM was explicitly designed to expose
it.  The current analysis is an operationally narrower diagnostic because it:

1. conditions on correct first-order belief answers instead of only reporting
   a conjunction score;
2. compares the belief answer one-to-one with the joining character's official
   binary information-access label;
3. reports uncertainty over independent conversations;
4. neutralizes A/B position preference and adds high-margin and strict-rotation
   robustness.

This can be a useful measurement contribution only if it yields a new,
falsifiable conclusion beyond “FANToM models are inconsistent.”  The immediate
promotion test is therefore the frozen matched-form control in
`docs/research/coling2027_fantom_matched_form_protocol_20261006.md`.  If the
conditional mismatch disappears under a shared Yes/No verification interface,
the branch is a task-form diagnosis rather than an independent regularity.  If
it survives the preregistered threshold in both named checkpoints, task format
and answer polarity become insufficient explanations, while wording and
reasoning-demand differences remain live.

## Claim boundary

Allowed now: this repository provides a conditional, one-to-one decomposition
of FANToM's established illusory-ToM target for two named checkpoints.

Forbidden now: claiming discovery of illusory ToM; introducing a new named
effect; inferring an internal source representation; claiming a causal
state-tracking mechanism; claiming human-like ToM or model-family generality.

