# ACL 2027 research plan: error-complete mechanisms of source selection

**Version:** 2026-11-19
**Status:** active research design; no new mechanistic result is claimed
**Working title:** **Beyond Decodability: Error-Complete Mechanistic Audits of Source Selection in Language Models**

## 1. Scientific object

The project should not try to prove that a universal set of "conflict neurons"
causes candidate-set vulnerability. The stronger and falsifiable object is:

> Can an internal explanation predict and causally reproduce both a model's
> correct source choices and its *specific hidden wrong winners* when a
> pairwise ToM item is expanded to a semantically licensed candidate set?

This turns the existing behavioral finding into a mechanistic-evaluation
problem. It also admits a scientifically meaningful negative result: a method
may explain correct decisions while systematically omitting the computations
that produce errors.

The legacy vocabulary remains useful, but at distinct claim levels:

| Term | Role in the new study | Claim boundary |
|---|---|---|
| **Candidate-set identifiability** | Behavioral measurement object | Whether pairwise preference identifies the full-set winner. |
| **Typed source arbitration** | Operational description | Observable score competition among researcher-annotated source types; not an internal module. |
| **Language rewriting** | Controlled intervention | Changes linguistic realization while preserving the world and candidate identities. |
| **Subadditive composition** | Secondary interaction diagnostic | A residual relative to an additive null for vulnerability; not a universal language law. |
| **Source-relation structure** | Fixed-checkpoint diagnostic | A held-out, graded relation among source types tested through behavior, representations, and interventions; it is not a claim about how pre-training created the structure. |
| **Error-complete mechanism** | Highest internal claim in this paper | A compact intervention set that reproduces correct and exact wrong decisions on held-out worlds. |

## 2. What is already licensed

The frozen controlled bridge contains 20 independent worlds and 720 rows per
model. Its pairwise-to-full-set gaps are:

| Frozen checkpoint | Pairwise accuracy | Full-set accuracy | Gap |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | 71.39% | 63.61% | 7.78 pp |
| Llama-3.2-3B-Instruct | 70.97% | 48.47% | 22.50 pp |
| Mistral-7B-Instruct-v0.3 | 83.61% | 82.50% | 1.11 pp |
| Phi-3.5-mini-instruct | 75.42% | 74.72% | 0.69 pp |

This supports a **model-conditional controlled measurement gap**. It does not
yet support a natural-benchmark prevalence claim, a universal source-routing
law, or a general prediction of free-generation errors. The old pooled Qwen
generation estimate mixed an other-agent instruction target with a
queried-belief query target. Under the query-aligned replay its risk difference
is +1.01 pp with a 95% interval from -14.90 to +21.80 pp: the negative direction
was interface-confounded, while positive prediction remains unestablished.

The Phi row uses the joint prompt–candidate tokenization contract. The legacy
isolated-suffix artifact produced a spurious standalone whitespace token and
inflated the apparent gap to 7.08 pp; it is retained only as superseded audit
history and is not claim eligible.

The files under `acl2027_workspace/` that use generated activations, an FFT
over artificial axes, or hand-assigned Qwen/Llama parameters are software
smoke tests only. They are excluded from every empirical claim.

## 2.1 External benchmark portfolio (annotation-first)

The natural-evidence program will use released, already annotated benchmarks
as the default source of examples. We will not convert every benchmark into a
new four-way task, and we will not build a large in-house annotation set just
to make all datasets look uniform. Each benchmark keeps its original labels,
split, and scoring protocol; our audit is an additional diagnostic layer.

| Benchmark | Existing supervision and scope | Role here | Boundary |
|---|---|---|---|
| **FANToM** | Human-authored multi-party dialogue with asymmetric information and belief questions | Primary natural interaction benchmark | Released labels do not provide provenance for every plausible distractor |
| **OpenToM** | Narrative stories covering physical and psychological mental states | Primary narrative transfer benchmark and held-out prediction set | Answer labels do not automatically identify all competing sources |
| **ToMi** | Established false-belief stories and answer choices | Legacy-format robustness and contamination-sensitive comparison | Synthetic story structure limits natural-dialogue claims |
| **ToMBench** | Released bilingual multiple-choice ToM benchmark spanning social-cognition abilities | External ranking and decision-utility check | Benchmark options are not automatically provenance-matched candidates |
| **Hi-ToM** | Released higher-order ToM benchmark | Stress test for higher-order belief depth | Higher-order complexity is not equivalent to source competition |
| **BigToM** | Released social-reasoning controls and model-written evaluations | Auxiliary calibration and difficulty control | Model-written items are not treated as human-validated natural evidence |
| **COMMON-ToM** | Questions grounded in naturally occurring spoken dialogue | External natural-language check for option-free generation | It does not expose a complete candidate set without an audit overlay |
| **MuSeToM** | Human-validated belief-revision items derived from BigToM/OpenToM | Evidence-sufficiency and salient-cue control; report as a derived benchmark | It is not an independent source from BigToM/OpenToM and cannot create a second independent dataset claim |
| **Percept-ToMi / Percept-FANToM** | Released perceiver/access annotations over ToMi/FANToM contexts | Annotation-codebook precedent for information access | They label access, not a third answer value, and remain dependent extensions |

Canonical repositories, paper supplements, dataset versions, licenses, and
checksums are frozen in the replication manifest before scoring. A benchmark
can remain useful even when it fails provenance-audit eligibility: it then
contributes external validity or decision utility, not a provenance claim.

### Evidence tiers and minimal overlay

1. **Tier A — direct audit candidates.** Items expose a queried agent and a
   belief/reality contrast, and the released text permits an independently
   identifiable alternative source. Only these items enter the primary `H`,
   `W`, and `V` estimands.
2. **Tier B — external validity and prediction.** Items support stable answer
   mapping or free-generation evaluation but not a defensible provenance
   annotation. They test whether discovery-set vulnerability predicts errors
   outside the constructed candidate set.
3. **Tier C — stress and negative controls.** Items test higher-order belief,
   bilingual transfer, social reasoning, or model-written difficulty. They are
   reported separately and cannot be pooled into the primary ToM effect.

For every released item, a deterministic eligibility checker records queried
agent, reality state, answer type, recoverable competing source, candidate
uniqueness, normalization, and semantic validity of an offline candidate-set
audit. No label is guessed when a field is unavailable. Only the small Tier-A
residue requiring a provenance judgment is sent to human annotation; Tier-B/C
items remain unaltered. When annotation is necessary, two independent human
annotators and an adjudicator are required, with the same agreement and
insertion-validity gates as the primary natural-benchmark protocol.

### Dataset-level analysis plan

- **Discovery:** FANToM plus a preregistered subset of OpenToM; no locked-test
  item is used for candidate construction, threshold tuning, or component
  selection.
- **Cross-dataset test:** hold out OpenToM or COMMON-ToM when FANToM is the
  discovery source, and use reciprocal analyses where feasible.
- **External ranking:** score ToMBench, ToMi, and Hi-ToM in their original
  formats, then compare the audit-derived ranking. A ranking change is claimed
  only if defined before scoring and supported by clustered uncertainty.
- **Controls:** use BigToM and higher-order subsets to test whether any
  prediction is specific to source competition rather than generic difficulty,
  option position, or format effects.
- **Evidence sufficiency:** use MuSeToM to test whether hidden failures are
  specifically associated with accepting salient but epistemically insufficient
  cues. Treat all MuSeToM-derived rows as dependent on their parent benchmark
  for uncertainty and do not count them as an additional independent dataset.
- **Access-codebook transfer:** use Percept-ToMi/Percept-FANToM only to reuse
  documented access-labeling criteria; do not treat their perceiver labels as
  provenance gold or as independent natural evidence.
- **No convenience pooling:** report results stratified by dataset, language,
  task family, and answer format; do not generalize one benchmark to all ToM.

This shifts the burden of work toward reuse: established annotations, splits,
and answer keys are retained wherever possible, while our own annotation is
limited to provenance and insertion-validity fields that existing benchmarks
do not contain. Missing eligibility is reported as a boundary, never repaired
by guessed labels.

## 3. Core notation and primary estimands

For item/world (i), queried-belief candidate (b_i), reality candidate
(r_i), licensed candidate set (C_i), score (s_i(c)), and language
realization (z):

\[
P_i=\mathbb{1}[s_i(b_i)>s_i(r_i)],
\qquad
F_i=\mathbb{1}[s_i(b_i)>\max_{c\in C_i\setminus\{b_i\}}s_i(c)],
\]

\[
H_i=P_i(1-F_i),
\qquad
W_i=\arg\max_{c\in C_i}s_i(c),
\]

\[
V_i(z)=\max_{c\ne b_i}s_i(c\mid z)-s_i(b_i\mid z).
\]

`H` is the hidden-failure indicator, `W` is the exact full-set winner, and `V`
is signed vulnerability. The mechanism study must preserve `W`, not merely the
binary correctness label.

By default, `C_i` is an **evaluator-side audit set**: all licensed continuations
are scored against the same unchanged prompt. Expanding the offline maximum
reveals what pairwise evaluation omitted, but does not show that the model
reacts causally to seeing a larger option set. Any claim about contextual
choice-set dependence requires a separate arm in which the candidate list is
visible in the prompt and the model is rescored under cyclically balanced order
and labels. These two estimands must never be pooled or described as the same
intervention.

For an explanation/intervention (E) producing winner \(\widetilde W_i^E\):

\[
A_{\text{correct}}(E)=
P(\widetilde W_i^E=W_i\mid W_i=b_i),
\]

\[
A_{\text{error}}(E)=
P(\widetilde W_i^E=W_i\mid H_i=1).
\]

The primary mechanistic display plots (A_{\text{correct}}) against
(A_{\text{error}}). A single pooled fidelity number is prohibited because it
can hide failure on the rarer error class. Secondary outcomes are exact
wrong-source-type agreement, full score-distribution divergence, and change in
the focal-minus-winner margin.

## 4. Research questions and falsifiable predictions

### RQ1 — Is hidden failure internally predictable before full-set scoring?

At the end of the query, before appending candidate continuations, do model
states predict `H` and the omitted winner type on held-out worlds beyond:

- pairwise margin;
- answer-token length and frequency;
- mention count and position;
- template, lexical family, and evidence order?

**Prediction P1:** a cross-fitted representation model improves held-out log
loss for `H` and `W` over the complete behavioral/surface baseline. Forward
decodability alone does not pass this gate; the direction/subspace must also
support reverse prediction on held-out rewrites and out-of-template transfer.

**Falsifier:** no improvement on the locked test set, or improvement that
vanishes under lexicon/template transfer.

### RQ2 — Which internal basis, if any, supports an error-complete account?

Compare, at matched causal budgets:

1. native post-gating MLP neuron units;
2. recurrent neuron communities discovered by attribution co-occurrence;
3. transcoder/SAE features;
4. low-rank residual-stream subspaces;
5. matched random same-layer and high-activation controls.

**Prediction P2:** no basis is assumed to win. A valid basis must show held-out
functional stability, necessity, bounded sufficiency, and exact-error
reproduction. If raw neurons win, that supports transfer of the Goodfire
hypothesis to this task; if communities or learned features win, the result
identifies the needed granularity instead.

**Falsifier:** component identity is bootstrap-unstable, effects do not exceed
matched random controls, or correct agreement is high while error agreement is
near chance.

### RQ3 — Is source competition organized by a transferable relation in a fixed checkpoint?

The project does **not** train, continue pre-train, fine-tune, or LoRA-adapt a
model. Work on latent taxonomies is used only to derive fixed-checkpoint tests:
graded generalization, hierarchical geometry with permutation nulls, and
context-implied regrouping. These tests can establish how an existing model
uses source relations at inference time, but not how those relations arose.

**Prediction P3:** a source-relation model frozen on discovery worlds predicts
candidate margins and exact wrong-winner migration on held-out lexicons and
templates. Context demonstrations that imply a conflicting grouping should
shift behavior, representation, and the nominated causal components in a
coherent direction, without changing model weights.

**Falsifier:** within-relation transfer is no stronger than matched cross-
relation transfer, geometric alignment is indistinguishable from permutation
controls, or context-induced geometric changes fail to predict behavioral or
causal changes.

### RQ4 — Are mechanisms stable under meaning-preserving language rewrites?

**Prediction P4:** explanation stability is highest for meaning-preserving
surface rewrites. Changes in task-description informativeness or
representational format may selectively change `H`, `W`, and the causal effect
of a nominated component, even though the world and candidate identities remain
fixed. Any subadditive composition result is checkpoint- and construction-
conditional.

**Falsifier:** semantically matched rewrites completely replace the selected
components or reverse their causal effects without a corresponding behavioral
change.

## 5. Experimental program

### Experiment 0 — Evidence and split freeze

Before any new model pass:

1. Label every artifact as `mock`, `smoke`, `exploratory`, or `confirmatory`.
2. Generate a new controlled corpus with fresh event structures, names,
   locations, and candidate vocabularies.
3. Group by world and create **discovery**, **validation**, and **locked test**
   splits that are simultaneously world-, template-, and lexicon-disjoint.
4. Determine the number of worlds by simulation from the frozen effect-size
   range, targeting the smallest effect of substantive interest rather than
   the observed maximum. Record the simulation and seed before scoring.
5. Freeze checkpoint revisions, tokenizer files, precision, prompt interface,
   candidate scoring rule, component budgets, and exclusion rules.

The existing 20-world bridge can be used for feasibility and power simulation,
not for selecting components and then claiming independent confirmation.

### Experiment 1 — Behavioral expansion and matched rewrites

Factor the controlled worlds by:

- topology: reality only / other-agent / object / other-agent + object;
- provenance realization: source-bearing / matched generic;
- query relevance: relevant / irrelevant source mention;
- assertion: direct / reportative attribution;
- description order and evidence order;
- negation/evidence construction;
- epistemic verb family and fact-check instruction;
- explicit lack-of-knowledge / event-hiding / free-form explanation / direct
  answer;
- response channel: exact-prefix sequence score / balanced multiple choice /
  option-free generation / verifiable action;
- candidate order with exact cyclic balance.

Estimate `H`, `W`, and `V` by named model with world-cluster bootstrap and a
hierarchical model containing model-by-factor interactions. Do not pool across
models into a universal source effect. Mistral's small existing gap makes it a
useful negative-control checkpoint rather than a failed replication.

**Interaction lock from the GPU discovery audit (2026-11-22).** Before any
confirmatory scoring, task-description information must be an explicit factor,
not a pooled nuisance. In the 120-world engineering audit, Qwen, Llama, and
Phi showed lower `H` under source-complete than minimal framing, whereas
Mistral showed the opposite `P/F` direction. The confirmatory analysis must
therefore retain the `model × task-description × topology` interaction, report
cell-level estimates, and prohibit a pooled sign claim when the interaction is
material. The audit is exploratory and claim-ineligible; it changes the
estimand specification, not the scientific result.

Add one bounded visible-choice arm on a preregistered subset. Compare the
unchanged-prompt evaluator audit with prompts that expose two and four licensed
candidates, using cyclic order/label balance and identical candidate strings.
This arm tests actual choice-set dependence (including possible IIA violations);
the main offline audit tests measurement identifiability. A change in the
offline `max` alone is not evidence that candidate visibility changed the
model's computation.

### Experiment 2 — Pre-output representation prediction

Extract residual states and MLP intermediate activations at the final query
token, before any candidate continuation. For each layer:

1. fit multinomial and binary regularized probes on discovery data;
2. tune only on validation data;
3. compare with the full behavioral/surface baseline on locked test worlds;
4. test reverse predictivity from the claimed source coordinates back to the
   activation state;
5. test transfer across lexicon, template, and rewrite families;
6. run label permutations within world and source-frequency-matched controls.

Primary metrics are held-out log loss and calibration, not in-sample accuracy.
Geometry plots are descriptive unless accompanied by these predictive and
causal tests.

### Experiment 3 — Basis tournament and discovery

Use the discovery split to nominate components from four bases. Equalize:

- the number of active scalar units or effective rank;
- the layers available to the method;
- the number of prompts used for discovery;
- intervention compute;
- sparsity/reconstruction operating points where applicable.

For raw neurons, measure activation, gradient-times-activation, and
domain-wide consistency. For communities, build a neuron co-attribution graph
and detect groups without source labels. For transcoders/SAEs, train multiple
seeds and widths. For residual subspaces, use cross-fitted low-rank directions.

Minimum diagnostics:

- feature correlation and alternative equivalent selections;
- bootstrap selection stability;
- sparse-versus-dense ranking agreement;
- seed/width stability for learned dictionaries;
- cross-rewrite and cross-template functional consistency;
- random same-layer, high-activation, and magnitude-matched controls.

Detection and unique localization must be reported as separate conclusions.

### Experiment 4 — Error-complete causal evaluation

Freeze selected components before opening the test labels. Run four tests:

1. **Necessity:** ablate the selected set and measure the change in the exact
   winner and winner margin.
2. **Bounded sufficiency:** within only the selected layers, retain the selected
   units while ablating other units; explicitly avoid claiming whole-model
   sufficiency.
3. **Counterfactual patching:** patch activations between matched versions of
   the same world that differ in source relevance, provenance, or rewrite.
4. **Exact-error replay:** measure (A_{\text{correct}}) and
   (A_{\text{error}}) separately on locked worlds.
5. **Cross-axis use:** intervene on a source/belief component and test its
   directionally preregistered effect on the exact candidate winner,
   option-free source error, and belief-conditioned action. A change on the
   source probe alone is insufficient.

A component set is **error-complete for this task and checkpoint** only if:

- it beats all matched control distributions on exact-error agreement;
- the lower confidence bound of its error-agreement lift is above the frozen
  minimally important effect;
- correct-decision agreement remains within a preregistered non-inferiority
  margin;
- the effect transfers to at least one held-out rewrite family;
- the claim names the checkpoint, task, layer scope, and intervention.

Cross-architecture neuron transplantation is excluded: dimensions and learned
coordinate systems are not commensurate. Cross-model comparison is functional
and behavioral, not weight copying.

### Experiment 5 — Fixed-checkpoint source structure and contextual override

This experiment transfers analysis ideas from *Latent Taxonomies* without
replicating its training intervention. All checkpoints remain immutable. There
is no optimizer, synthetic corpus injection, continued pre-training, fine-
tuning, or parameter update.

#### Relational construction

Construct held-out worlds whose source relations form a balanced hierarchy,
while keeping agent names and candidate vocabularies lexically disjoint:

```text
information-bearing source
├── perceptual
│   ├── current witness
│   └── stale/occluded witness
└── testimonial
    ├── direct report
    └── hearsay report

non-epistemic mention
└── object/location distractor
```

The hierarchy is an experimental coding of source relations, not an assertion
that the model contains the same named taxonomy. Hold out agent-event and
source-property combinations so that a discovered relation must transfer.
Pseudoword identities and disjoint evaluation vocabularies prevent lexical
memorization from supplying the result.

#### Factors

- frozen checkpoint/model family;
- source-relation distance and query relevance;
- hierarchy-consistent, conflicting, and relation-shuffled in-context
  demonstrations;
- context support (0/1/2/4 demonstrations), with token-matched irrelevant
  controls;
- task-description information: minimal query-only framing, source-complete
  operational framing, and token-matched irrelevant detail;
- language realization and candidate-order rotation.

Randomize these prompt factors within checkpoint and world. Analyze context
support categorically rather than imposing a linear dose response. The key
contrast is whether relevant task information and consistent demonstrations
selectively improve the exact queried-source winner, relative to irrelevant
information with the same token budget. Do not create a misleading-description
condition that changes the underlying world or candidate license.
Not every listed nuisance factor needs a full Cartesian crossing: use a
balanced fractional factorial, but fully cross task-description information
with context support on the preregistered subset. Freeze the design and size by
world-cluster power simulation before scoring.

#### Outcomes

1. within-relation versus matched cross-relation transfer of candidate-margin
   changes;
2. held-out hierarchical alignment using ARI/tree-distance statistics with
   relation-shuffled and label-permutation nulls;
3. full candidate-set winner, hidden-failure rate, and exact winner migration;
4. context-support response curves under consistent versus conflicting
   groupings;
5. functional stability and effect-direction changes of the preregistered
   components from Experiments 3–4.

This branch can support only a fixed-checkpoint claim: source competition is
organized by a transferable relation under the tested prompts, and context can
or cannot reorganize its use. It cannot support a developmental or pre-training
origin claim. Geometry alone is insufficient; behavior and causal effects must
co-vary with the context intervention.

### Experiment 6 — Language representation, rewriting, and composition

Reanalyze the old language manipulations at the new object level:

- change in `H`, `W`, and `V`;
- change in pre-output failure prediction;
- functional stability of selected components;
- exact-error agreement after rewrite;
- migration of the wrong winner among reality, other-agent, and object types.

Add a bounded, fixed-checkpoint representation contrast while preserving the
same world, query, candidate identities, and correct answer:

- fluent prose;
- a typed source table with the same facts;
- a compact symbolic source-relation notation.

Keep answer candidates verbatim across these conditions. Add token-matched
neutral material where needed, randomize candidate order independently, and
validate semantic equivalence mechanically for synthetic items and with human
review for natural items. Cross representation format with task-description
informativeness only on the preregistered subset, so format is not confounded
with how much evidence the prompt supplies. The primary representation
estimands are changes in `H`, exact `W`, and `V`; hidden-state geometry is
secondary and cannot alone support a schema claim. Report paired
representation contrasts in `V`, hidden-failure risk, exact-winner migration,
and winner-provenance migration, clustered by world. Lock one representation
family for discovery and a disjoint family for transfer.

#### Fu–Zheng language/ICL transfer, with frozen checkpoints only

Use the language-representation, in-context composition, and context-utilization
work associated with Jingwen Fu and Nanning Zheng as design constraints, not as
authorization to train a new model. Split the inference-only study into two
bounded blocks rather than an unpowered full Cartesian sweep.

**Block 6A — representation × task description.** Fully cross fluent prose,
typed source table, and compact symbolic notation with three task-description
conditions: minimally specified, explicitly source-typed, and token-matched
irrelevant control. The world, query, licensed candidates, correct answer, and
candidate strings are identical across cells. This tests whether a purported
schema/source mechanism is stable to representation, or merely recovers after
the prompt supplies more task information.

**Block 6B — demonstration structure × position.** Build fixed demonstration
banks with five frozen selection conditions:

1. source-relation matched, lexically dissimilar, diverse, atomic examples;
2. surface-similar but source-relation-mismatched examples;
3. source-relation matched but structurally repeated examples;
4. source-relation matched compound examples with the same primitive coverage;
5. irrelevant examples matched for token budget.

Place the decisive evidence and demonstrations at early, middle, and late
positions using a balanced Latin-square renderer. Keep the answer query last in
all conditions. This separates failure to retrieve available evidence from
failure to arbitrate among retrieved sources. Add a held-out recursive split in
which familiar source primitives appear in unseen nesting/order structures;
this is an evaluation split, not a training curriculum.

This block transfers three specific design lessons rather than their model-
training procedures. [How Do In-Context Examples Affect Compositional
Generalization?](https://aclanthology.org/2023.acl-long.618/) motivates the
structural-similarity, diversity, and atomicity controls;
[Skill-Based Few-Shot Selection for In-Context
Learning](https://aclanthology.org/2023.emnlp-main.831/) motivates the
source-relation-versus-surface-similarity contrast; and [Make Your LLM Fully
Utilize the
Context](https://proceedings.neurips.cc/paper_files/paper/2024/hash/71c3451f6cd6a4f82bb822db25cea4fd-Abstract.html)
motivates the early/middle/late position control and multi-segment evidence
integration check. The last paper's training remedy is explicitly excluded:
only its fixed-checkpoint probing factors are reused here.

Primary estimands are exact `W`, `H`, and `V`, plus the within-world contrasts
for structural match versus surface match, diversity versus repetition, atomic
versus compound support, and middle versus edge evidence placement. Secondary
estimands are cross-representation prediction of the exact wrong winner and
cross-representation transfer of the preregistered causal component effect.
Estimate checkpoint × factor interactions explicitly; do not average them into
a universal prompt rule.

This subdesign passes only if (i) source-relation structure predicts exact
winner migration beyond lexical similarity, length, and position; (ii) the
prediction transfers to a disjoint lexical/representation family; and (iii) the
nominated component's causal effect beats norm-matched random components under
at least one held-out representation without reversing under its paired
semantic-equivalence control. If behavior changes but the component effect does
not transfer, report representation-conditional arbitration rather than an
invariant schema. If the effect disappears after token/position matching,
classify it as an interface confound. None of these results licenses a claim
about pre-training origin, learning dynamics, or language acquisition.

For two rewrites (A,B), retain the prior interaction diagnostic:

\[
\rho_{AB}=[V(AB)-V(0)]-\{[V(A)-V(0)]+[V(B)-V(0)]\}.
\]

Call negative values subadditive only relative to this frozen additive null,
for the named checkpoint and manipulation. Test the same residual for the
causal component effect, but do not promote it to the paper's main law. Report
the interaction by checkpoint and construction rather than as a pooled
language-composition law.

### Experiment 7 — External bridge

After genuine human validation is available, apply the frozen representation
and mechanism tests to FANToM and a narrative false-belief benchmark. This gate
remains separate:

- no LLM annotation substitutes for two independent humans and adjudication;
- no natural prevalence or benchmark ranking claim is made beforehand;
- score, multiple-choice, generation, and action prompts share a registered
  renderer and exact prompt hashes wherever the estimand requires the same
  interface;
- external success requires item-level prediction of option-free exact-source
  errors and an independently verifiable action endpoint, not only a mean drop
  under extra multiple-choice options;
- the primary generation/action endpoint contains no preceding belief report.
  Report-first conditions are separate randomized interventions, not passive
  measurements.

Run four paired elicitation arms on the same held-out worlds:

1. generation/action only;
2. belief report followed by generation/action in the same context;
3. belief report and action in separated contexts;
4. format/order-matched neutral report followed by action.

This design estimates whether asking for a mental-state report changes the
behavior whose use of that state is being evaluated.

## 6. Evidence ladder and allowed language

| Level | Required evidence | Allowed phrasing |
|---|---|---|
| L0 Association | activation/score correlation | "associated with" |
| L1 Prediction | locked out-of-world prediction beyond baselines | "predicts hidden failure" |
| L2 Causal effect | intervention beats matched controls | "causally contributes under intervention X" |
| L3 Error completeness | necessity/bounded sufficiency plus exact correct and wrong-winner replay | "error-complete explanation for task T, model M, layers L" |
| L4 Structural transfer | held-out relation transfer plus coherent context intervention across behavior, representation, and causal effects | "uses a transferable source relation under the evaluated fixed-checkpoint conditions" |
| L5 External validity | human-validated natural datasets and option-free behavior | "generalizes to the evaluated natural benchmarks" |

No result may skip a level. In particular, a neuron description, linear probe,
cluster plot, or attribution score cannot license L2–L4 language.

## 7. Decision gates and stop rules

### Gate A — representation value

Proceed to large causal sweeps only if pre-output states improve locked-test
prediction beyond the full behavioral/surface baseline. If not, retain the
behavioral paper and stop the mechanistic escalation.

### Gate B — basis stability

Proceed only for bases whose functional effects survive seeds/bootstraps and
rewrite transfer. If raw neurons fail but communities/features pass, report
the granularity result. If all fail, the honest result is that the tested
bases do not localize the phenomenon.

### Gate C — exact errors

If an explanation reproduces correct choices but not hidden wrong winners,
do not call it the mechanism. This negative pattern is itself the central
finding if it is stable across checkpoints and controls.

### Gate D — structural and contextual linkage

Pass only if the preregistered relation predicts held-out behavior above
surface baselines and a context-implied regrouping produces coherent changes in
candidate margins, representation, and causal effects. If geometry changes
without behavior, or behavior changes without the claimed internal signature,
reject the source-structure account. No outcome licenses a pre-training-origin
claim.

### Gate E — external validity

Evaluate four separately reported sub-gates:

- **E1 decision consequence:** the natural candidate audit changes a frozen
  benchmark/model-selection conclusion or produces preregistered selection
  regret under the pairwise policy;
- **E2 option-free prediction:** `H`, `W`, or `V` adds held-out, cross-dataset
  prediction of the exact omitted-source generation error beyond surface and
  pairwise-margin baselines;
- **E3 action validity:** the same audit predicts an independently verified
  belief-conditioned action failure;
- **E4 transport:** the effect survives the frozen renderer/interface and the
  prespecified model family boundary.

If these fail, retain the controlled claim and remove general benchmark-impact
or natural-behavior language.

### Gate F — elicitation non-interference

Before interpreting an explicit-belief/action mismatch, compare the four paired
elicitation arms from Experiment 7. Pass only if adding a belief report changes
the primary action/generation endpoint by less than the preregistered
equivalence margin, or if the paper explicitly models the change as an
interface-conditional intervention. A non-equivalent report-first effect may be
scientifically valuable, but it cannot be called the model's unelicited belief-
use failure.

## 8. Execution order

| Phase | Work | Dependency | Deliverable |
|---|---|---|---|
| 0 | Evidence audit, artifact registry, split/power freeze | none | immutable protocol + manifests |
| 1 | Fresh behavioral corpus and rewrites | Phase 0 | behavioral landscape |
| 2 | Pre-output predictive tests | Phase 1 | Gate A verdict |
| 3 | Matched basis tournament | Gate A | stable component candidates |
| 4 | Error-complete causal replay | Gate B | Gate C verdict |
| 5 | Fixed-checkpoint source-relation and context-override test | Phases 1–4 | Gate D verdict |
| 6 | Rewrite/composition stability | Phases 3–4 | scope and robustness map |
| 7 | Human-validated natural bridge and elicitation controls | genuine annotation | Gate E/F verdicts |

The first GPU run should therefore be a small, real activation-extraction and
intervention smoke test on frozen Qwen/Llama rows—not another synthetic
spectral pilot. Scale-up is authorized only after the extraction unit, token
position, candidate scoring interface, and intervention semantics are verified
row by row.

## 9. Paper-level contribution if the gates pass

The strongest defensible contribution would be:

> Pairwise ToM evaluation hides model-specific full-set errors. We introduce
> an error-complete mechanistic audit that requires internal explanations to
> reproduce a model's exact wrong winners as well as its correct decisions,
> compare competing representational bases under matched causal tests, and
> test whether source-selection behavior follows a transferable relation and
> remains coherent under context-implied regrouping in frozen checkpoints. The
> external bridge predicts unelicited option-free and action errors while
> explicitly measuring whether belief elicitation changes the outcome.

If only the negative mechanism result survives, a still coherent paper is:

> Standard internal explanations can preserve correct source selection while
> failing on the candidate-set errors that behavioral audits reveal.

That outcome is preferable to manufacturing a universal source-neuron story;
it directly tests when mechanistic interpretability explains the behavior that
evaluation misses.

## 10. Planned main figures

1. **Worked decision trace:** one world that passes pairwise scoring but selects
   a typed wrong winner in the full set, with the intervention target shown.
2. **Behavioral landscape:** named-model `H` and winner-type distributions over
   fresh worlds and rewrites.
3. **Basis tournament:** (A_{\text{correct}}) versus
   (A_{\text{error}}), with matched controls and confidence intervals.
4. **Causal trace:** necessity, bounded sufficiency, and counterfactual patching
   for a preregistered component set.
5. **Source-relation conflict map:** context support versus behavioral winner
   migration, representational alignment, and causal-effect stability.
6. **Rewrite stability:** behavioral change and functional component stability,
   with the composition residual as a secondary panel.

## 11. Immediate repository actions

- Treat `acl2027_workspace/generate_mock_activations.py`, the FFT pilot, and
  L-theory scorecard as retired smoke/proxy artifacts.
- Use `acl2027_workspace/evidence_status_20261119.json` as the source of truth
  for claim eligibility.
- Build the real extraction smoke test around the existing frozen score rows
  and exact checkpoint/tokenizer identities.
- Freeze a fresh world/template/lexicon split before selecting neurons or
  features.
- Implement exact-error replay and matched random controls before adding any
  automated neuron-description layer.
- Enforce the scope boundary in code and preregistration: no model training,
  continued pre-training, fine-tuning, LoRA, or parameter updates. Pre-training
  papers may motivate fixed-checkpoint hypotheses only.
- Keep the recent-literature map in
  `docs/research/acl2027_recent_literature_202608_11.md` updated through the
  final preregistration date.
