# ACL 2027 recent-literature map: August–November 2026

**Search cutoff:** 2026-11-20 (Asia/Shanghai)  
**Window:** 2026-08-01 through 2026-11-20  
**Scope:** ToM evaluation, candidate-set measurement, option-free and action
validity, mechanistic interpretability, representation identifiability,
neuron/feature bases, and contextual conflict relevant to typed source
selection. Pre-training papers are included only when they yield a testable
hypothesis for an immutable, off-the-shelf checkpoint.  
**Source policy:** arXiv records and author/institution pages are primary
sources. Goodfire posts are marked as gray literature rather than peer-reviewed
evidence.

The November 20 rescan returned the already included ToM action-gap,
mechanistic-error, context-use, and Fu--Zheng records; no additional paper met
the rule below of changing an estimand, control, falsifier, or claim boundary.

## Executive synthesis

The recent literature does not justify jumping from a decoded source label to
a claim about an internal source-routing mechanism. It instead creates six
requirements for the ACL 2027 study:

1. **Explain exact errors, not only correct decisions.** A component set that
   reproduces success but not the model's specific wrong winner is incomplete.
2. **Make the representational basis an empirical comparison.** Raw neurons,
   neuron communities, transcoder features, and residual subspaces compete
   under the same held-out causal tests; none is privileged in advance.
3. **Test identifiability and stability.** A readable feature is not necessarily
   an intrinsic or uniquely localized feature.
4. **Keep the project fixed-checkpoint only.** *Latent Taxonomies* contributes
   graded-relation, permutation-null, and context-conflict ideas, but its
   continued-pre-training method is outside this project's scope. No result in
   this project may be described as developmental or as identifying a
   pre-training origin.
5. **Stress-test explanations under language rewrites.** If semantically
   matched rewrites change the purported mechanism, that instability is part
   of the finding, not noise to hide.
6. **Do not claim candidate expansion or error-aware circuits as firsts.**
   Recent work already studies both. The defensible novelty is the conjunction
   of provenance-licensed source candidates, exact hidden winners, matched
   rewrites, and an error-complete causal audit.

## Source matrix

### August 2026

| Date | Work | What it establishes | Consequence for our design |
|---|---|---|---|
| Aug 10 | [Intrinsic Structure: Spectral Identifiability for Mechanistic Interpretability](https://arxiv.org/abs/2608.10172) | Proposes a coordinate-free Koopman spectrum and explicitly separates an identifiable object from a legible decomposition. | Retire arbitrary FFTs over token positions or hidden dimensions. Any spectral branch needs a defined dynamical operator, convergence analysis, and a claim limited to the identifiable object. |
| Aug 3 (arXiv; ACL paper appeared in July) | [PICTURE: Enhancing Theory-of-Mind in Large Language Models by Revealing, Not Hiding, Characters' Lack of Knowledge](https://aclanthology.org/2026.acl-long.1674/) | Uses free-form perspective-taking with explicit lack-of-knowledge reasoning and reports an average 7.3% improvement on false-belief tasks. | Cross explicit lack-of-knowledge/event-hiding with direct answer versus explanation; do not let multiple-choice scoring stand in for pragmatic inference. |
| Aug 5 | [Evaluating Theory of Mind in Reasoning Models](https://arxiv.org/abs/2608.04646) | Tests robustness of ToM conclusions across reasoning-model settings. | Treat robustness across elicitation and reasoning interfaces as a measurement requirement, not as a new ToM construct. |
| Aug 10 | [Avalon-ToM-Bench](https://arxiv.org/abs/2608.09638) | Separates epistemic versus motivational state and inference versus action in a 2-by-2 evaluation, with a substantial probe-to-generation gap. | Pre-register state inference and downstream use as distinct axes; a readable source state cannot substitute for generated/action behavior. |
| Aug 25 | [RACE: Scalable Statistical Estimation of Functional Consistency in LLM Neurons](https://arxiv.org/abs/2608.24758) | Estimates domain-wide neuron consistency and validates selected neurons by perturbation. | Use population-level consistency and perturbation, not a handful of high-activation examples, when screening candidate neurons. |
| Aug 27 | [Planting a Latent Variable in Natural-Looking Text](https://arxiv.org/abs/2608.26887) | Plants a controlled latent process in natural-looking text and tests both posterior tracking and induced geometry. | Use only its separation of behavioral tracking from geometry as an analysis template. Its training intervention is out of scope. |
| Aug 18 | [Whether LLMs Can Navigate Beliefs and Facts Depends on How You Phrase It](https://arxiv.org/abs/2608.17809) | Across 10 LLMs and 18 epistemic expressions, reports belief-versus-fact gaps from +50 to -14 points and identifies default fact-checking as one source of error. | Add epistemic verb and fact-check instruction factors; test whether the exact wrong winner migrates between belief and reality. This is a direct language-rewrite competitor, not generic background. |
| Aug 21 | [CARD: Diagnosing Belief to Action Routing Failures in Vision Language Models](https://arxiv.org/abs/2608.20763) | Shows that decodable belief states need not be used in downstream action prediction and introduces a cross-axis steering diagnostic. | Gate A cannot stop at source decodability. A source direction must predict or causally change the candidate decision, with matched random steering controls. |
| Aug 21 | [Belief Without Behavior](https://arxiv.org/abs/2608.20975) | Separates mental-state inference from coordinated behavior across verbal and nonverbal channels. | Keep source selection and downstream action as distinct endpoints; success on one cannot substitute for the other. |

### September 2026

| Date | Work | What it establishes | Consequence for our design |
|---|---|---|---|
| Sep 2 | [Large Language Models in Resolving Contextual Knowledge Conflicts](https://arxiv.org/abs/2609.03148) | Introduces six contextual-conflict types, reports an early-evidence bias, studies conflict geometry, and tests activation steering. | Include evidence order as a nuisance/control factor and distinguish conflict detection from selecting the queried source. |
| Sep 14 | [The Misery of Mechanistic Interpretability: A Formal Perspective](https://arxiv.org/abs/2609.15533) | Shows that small semantic perturbations can flip dominant interpretable features in replacement networks. | Language-rewrite stability becomes a confirmatory gate for any feature or circuit explanation. |
| Sep 21 | [Topographic Training Concentrates Causal Circuits Without Improving Neuron Monosemanticity](https://arxiv.org/abs/2609.24379) | Reports a dissociation between circuit-level causal concentration and neuron-level monosemanticity. | Do not equate clean neuron labels with a better causal explanation; score neuron and circuit evidence separately. |
| Sep 24 | [Hallucination Neurons and Where to Find Them](https://arxiv.org/abs/2609.29781) | Demonstrates that predictive sparse structure can coexist with non-unique neuron selection; proposes correlation, bootstrap, dense/sparse, random-intervention, and cross-dataset checks. | Adopt these checks as minimum localization diagnostics and report detection separately from unique localization. |
| Sep 28 | [Rethinking Circuit Evaluation: Do Circuits Explain Model Errors?](https://arxiv.org/abs/2609.35686) | Finds that circuits can reproduce correct behavior while missing most model errors; argues for exact error reproduction. | This is the direct methodological anchor: evaluate correct-winner agreement and wrong-winner agreement separately. |
| Sep 30 | [Parameter Symmetries Determine Representational Geometry in Overparameterized Nonlinear Networks](https://arxiv.org/abs/2609.39078) | Shows how function-preserving symmetries can reshape representation geometry and specifies when geometry can be identifiable. | Geometry alone cannot license a computational mechanism; causal and symmetry-aware controls are mandatory. |
| Sep 2 | [ObserverBench](https://arxiv.org/abs/2609.03026) | Evaluates internal estimates through downstream intervention/decision loss rather than description plausibility alone. | Add fixed-budget error screening and action loss to the utility gate. |
| Sep 18 | [Replication Without Persistence in Hosted LLMs](https://arxiv.org/abs/2609.22478) | Separates replication under a historical configuration, measurement sensitivity under a rebuilt instrument, and persistence under a common instrument. | Freeze renderer, tokenizer contract, model identity, and prompt hash; report reproduction, interface sensitivity, and cross-model persistence as different claims. |
| Sep 26 | [Overwhelmed by Choice](https://arxiv.org/abs/2609.32809) | Shows candidate-set-size degradation up to hundreds of choices, gold-margin collapse, and early-option dominance; hierarchy/permutation inference partly repairs it. | This is a direct measurement competitor. Our four-option effect must be separated from generic set-size and position effects using cyclic candidate balance, fixed set size, and provenance-matched controls. |

### October 2026

| Date | Work | What it establishes | Consequence for our design |
|---|---|---|---|
| Oct 11 | [Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](https://arxiv.org/abs/2610.15836) | Injects a latent hierarchy during continued pre-training, tracks category-based induction, recovers a tree from representations, and tests contextual override. | Transfer only three ideas to fixed checkpoints: graded relation tests, hierarchy statistics with permutation nulls, and consistent-versus-conflicting in-context grouping. Do not train models or make origin claims. |
| Oct 14 | [Sparse Transformer: a Controlled Testbed for Mechanistic Interpretability](https://arxiv.org/abs/2610.19907) | Builds a model with a known sparse reference basis and compares transcoders with SAEs against that basis. | Include a ground-truth or planted-mechanism control before trusting basis-comparison metrics on large models. |
| Oct 15 | [Neural Networks Are Already Clean](https://already-clean.goodfire.com/) | Goodfire argues, as an informal working hypothesis, that native mechanisms and recursive generalization may be more legible than assumed; it explicitly describes its broad evidence as qualitative. | Treat native neurons as a serious candidate basis, not a settled fact. The essay motivates a test; it is not evidence for our models. |
| Oct 17 | [Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise](https://arxiv.org/abs/2610.24521) | Reports that neuron-aligned transcoder features are more stable than many non-neuron features. | Compare raw neuron poles with learned features on stability and causal fidelity instead of assuming a transcoder advantage. |
| Oct 2 | [Are We Recovering Mechanisms?](https://arxiv.org/abs/2610.02098) | Shows that common intervention-faithfulness evaluations can mis-rank mechanisms when the intervention itself distorts context. | Evaluate every nominated mechanism under zero, mean, matched-resampling, and context-restored interventions; a ranking that flips across baselines cannot support an error-complete claim. |
| Oct 4 | [Slaying the Hydra](https://arxiv.org/abs/2610.04017) | Studies component interactions and backup behavior that invalidate isolated-component interpretations. | Add set-level interaction and backup-path tests instead of summing singleton effects. |
| Oct 12 | [The Belief-Action Gap in Language Model Agents](https://arxiv.org/abs/2610.17444) | Finds that state/value information can be represented more reliably than it controls behavior; action preferences sharpen around a commitment point, while targeted residual steering does not beat a norm-matched random control in the reported setup. | Extract both pre-output state and decision-margin trajectories; require targeted intervention to beat matched random controls rather than interpreting decodability as routing. |
| Oct 8 | [BeliefScope](https://arxiv.org/abs/2610.11305) | Separates evidential support from social or linguistic pressure and reports interface-conditional belief profiles. | Cross evidence access with pressure/phrasing, and report interface strata instead of pooling them into a universal belief score. |
| Oct 12 | [Beyond Successful Play](https://arxiv.org/abs/2610.17310) | Audits latent social-state understanding beyond aggregate game success. | Do not use task reward or final accuracy as a proxy for source-state validity; retain state, decision, and action endpoints separately. |
| Oct 13 | [Jev-ToM](https://arxiv.org/abs/2610.18610) | Evaluates 11,117 questions from nine ToM benchmarks; a 108-family intervention expands answer-reason pairs from eight to sixteen and separates selection loss from output-validity failure. | We cannot claim candidate expansion itself as novel. Our object must remain provenance-licensed source underidentification, exact hidden winners, fixed-size provenance controls, and item-level generation prediction. |
| Oct 13 | [Beyond Belief Nesting](https://arxiv.org/abs/2610.17777) | Argues that nominal belief order can overstate the effective reasoning order of an item. | Audit effective information dependencies rather than labeling difficulty solely by surface-level belief nesting. |
| Oct 19 | [Is a Linear Probe Evidence of a Linear Representation?](https://arxiv.org/abs/2610.22655) | Shows why forward decodability is too permissive and proposes reverse predictivity, spectral concentration, and OOD generalization; its main empirical domain is vision. | Retain as a conceptual identifiability argument; use LLM-specific causal-probe work for the main empirical standard. |
| Oct 15 | [ToMStories](https://arxiv.org/abs/2610.22632) | Reports that strong models can approach humans on multiple choice while remaining much weaker in open responses. | A mean interface gap is no longer sufficient; `H` must add item-level, cross-dataset predictive value for open errors. |
| Oct 19 | [Correcting Attribution Patching with a Few Exact Measurements](https://arxiv.org/abs/2610.27393) | Calibrates cheap attribution-patching estimates using a small number of exact interventions. | Use gradient×activation only for discovery, then freeze and calibrate it against exact patching. |
| Oct 21 | [Asking What a Director Sees Changes What a Model Does](https://arxiv.org/abs/2610.29318) | Reports that inserting an explicit belief-report elicitation can change subsequent action by 12–88 points in the evaluated settings. | Add a report-first versus action-only non-interference experiment; an elicited belief-use gap is invalid if the elicitation itself changes the decision. |
| Oct 22 | [Diagnosing the Explicit-to-Applied ToM Gap](https://arxiv.org/abs/2610.31060) | Separates explicit belief answers from using those beliefs in downstream decisions. | Add a verifiable belief-conditioned action endpoint to the external-validity gate. |
| Oct 25 | [Beyond Belief: Misinformation and Action](https://arxiv.org/abs/2610.33962) | Finds that an inserted credibility-rating step changes harmful downstream action by about 15 points on average. | Treat intermediate reports and ratings as interventions; the primary option-free/action endpoint must be measured without them. |
| Oct 26 | [From Belief Inference to Task Action](https://arxiv.org/abs/2610.34759) | Shows that correct belief inference does not guarantee belief-consistent action. | Evaluate generation/source errors and downstream actions as distinct endpoints. |
| Oct 27 | [Who Knows What—and What Does It Support?](https://arxiv.org/abs/2610.36824) | Formalizes perspective-bounded evidence admissibility: evidence must be agent-accessible, source-preserving, and diagnostic of the queried state. | Turn candidate provenance into an explicit admissibility contract; controls must distinguish source accessibility, source identity, and query relevance. |

### November 2026 (through Nov 19)

| Date | Work | What it establishes | Consequence for our design |
|---|---|---|---|
| Oct 30 / arXiv Nov ID | [Circuit Oracle: Automating Attribution Graph Analysis via Natural-Language Queries](https://arxiv.org/abs/2611.00420) | Automates attribution-graph analysis but reports mixed task performance and context-specific revisions to global labels. | Agent-generated neuron descriptions are hypothesis generators; blinded held-out causal tests, not labels, decide validity. |
| Nov 5 | [Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety](https://arxiv.org/abs/2611.08438) | Surveys features, circuits, causal verification, learning dynamics, and failure modes in a unified evaluation framework. | Use an explicit evidence ladder from association to intervention to prediction and external behavior. |
| Nov 7 | [Perception, Not Reasoning, Limits Visual Theory of Mind](https://arxiv.org/abs/2611.10694) | A five-condition dissociation attributes much of a visual-ToM gap to scene-state extraction; reality bias accounts for 60% of false-belief failures in the reported setting. | Add an analogous text-state oracle/dissociation: distinguish failure to recover who observed what from failure to arbitrate among recovered sources. |
| Nov 10 | [Mechanistic Interpretability Needs a Logic of Inference](https://arxiv.org/abs/2611.14483) | Argues that observations inside a network require a disciplined inferential chain before becoming mechanism claims. | Every ACL claim will be paired with the intervention and falsifier that could defeat it. |
| Nov 10 | [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) | Goodfire studies Qwen3.6-35B-A3B neuron poles, sparsification, causal modes, and description-based prediction/simulation. This is institution-hosted technical gray literature, not proof of transfer to dense Qwen2.5/Llama checkpoints. | Reproduce only the transferable tests—functional sparsity, held-out activation prediction, damage simulation, and causal ablation—while keeping architecture transfer as an open question. |
| Nov 17 | [Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models](https://arxiv.org/abs/2611.23112) | Discovers recurring neuron communities in Llama-3.1-8B and tests necessity, within-layer sufficiency, and layer necessity on held-out prompts. | Add neuron communities as a middle-granularity competitor and retain the paper's qualification that sufficiency is limited to the tested layers. |
| Nov 12 | [MuSeToM](https://arxiv.org/abs/2611.16662) | Provides 2,415 human-validated belief-revision items from BigToM/OpenToM and shows frequent over-updating on salient but epistemically insufficient cues. | Add evidence sufficiency as a typed-candidate factor and consider MuSeToM as a human-validated external source after checking license/schema fit; do not rebuild this evidence from LLM labels. |
| Nov 13 | [Can Mechanistic Interpretability Help Explain LLM Agent Failures?](https://arxiv.org/abs/2611.18514) | On Qwen2.5-7B-Instruct, a pre-generation probe reaches 0.80 AUC and steering repairs up to 85% of failures, but a JSON-to-numbered-list format change cuts repair by about 27 points at the reported setting. | Make format-only interface transfer a hard mechanism-stability test, separate from semantic rewrites. |
| Nov 16 | [Pretty Linear Liars](https://arxiv.org/abs/2611.20371) | Finds that weakly regularized probes can prefer low-variance directions that predict labels yet intervene unfaithfully. | Freeze probe regularization on validation data and report predictive value and intervention faithfulness separately. |

## Publication-status ledger

The scientific weight of these sources is not interchangeable:

| Work | Status at cutoff |
|---|---|
| RACE | EMNLP 2026 Main paper |
| Whether LLMs Can Navigate Beliefs and Facts Depends on How You Phrase It | EMNLP 2026 Main; SAC Highlight Award |
| Overwhelmed by Choice | TAE workshop paper / arXiv preprint at cutoff |
| Parameter Symmetries... | NeurIPS 2026 main-conference paper; theoretical scope is a one-hidden-layer nonlinear network |
| Mechanistic Interpretability Needs a Logic of Inference | NeurIPS 2026 Interp4Discovery workshop oral |
| Circuit Oracle | Extended arXiv version of an ICML 2026 workshop paper |
| Latent Taxonomies | arXiv preprint / ICLR 2027 under review |
| Neural Networks Are Already Clean | Informal institutional essay and working hypothesis |
| Neurons as an Interpretable Basis | Institution-hosted technical article with experiments and a PDF; not peer-reviewed at cutoff |
| Other arXiv-only entries above | arXiv preprints unless a venue is explicitly stated |

## Transferable lessons from the November 17 Latent Taxonomies revision

- Model size is not a monotone induction penalty under a fixed data budget.
  Because this project does not train models, this is a caution against using
  parameter count as a causal explanation, not a new experimental factor.
- Faster memorization remains a correlational explanation, not an identified
  cause. This project makes no memorization-origin claim.
- The conflicting in-context taxonomy dominates from the first shot in the
  revised analysis. In the fixed-checkpoint context-conflict test, include the
  zero-shot baseline and freeze 1/2/4-support points rather than presuming a
  gradual crossover.
- Tree recovery is seed-dependent. Report hierarchical ARI, cophenetic or tree
  distance correlation, pre-injection baselines, and permutation nulls rather
  than a binary “tree recovered” statement.

## Jingwen Fu–Nanning Zheng line: language representation without model training

The relevant Jingwen Fu is the AI-theory researcher advised by Nanning Zheng,
not a same-name linguist. Their work is adjacent to linguistics through language
representation, in-context information, and compositional structure. It does
not license a claim that this project studies language acquisition or trains a
new model.

| Work | Verified status | Transfer to this project | Boundary |
|---|---|---|---|
| [Shaping Schema via Language Representation as the Next Frontier for LLM Intelligence Expanding](https://arxiv.org/abs/2605.09271) | arXiv preprint, May 10, 2026; Zhiqin Yang, Yuhan Liu, Jingwen Fu, Pei Fu, Bo Han, Masashi Sugiyama, Nanning Zheng | Add semantically equivalent natural-language, typed-table, and minimal symbolic source representations at inference time; compare behavior, activation, and causal-effect changes under frozen weights. | A representation-dependent result is not evidence for a uniquely identified internal “schema,” and the paper's broad position should not be treated as a settled theorem. |
| [Insufficient task description can impair in-context learning](https://doi.org/10.1016/j.inffus.2025.103116) | *Information Fusion* 120 (2025); Jingwen Fu is a coauthor, Nanning Zheng is not | Fully cross task-description informativeness with 0/1/2/4 consistent, conflicting, shuffled, and irrelevant demonstrations. This tests whether an under-specified queried source causes the model to ignore otherwise useful evidence. | Use the interaction as a fixed-checkpoint prompt effect; do not import the synthetic training mechanism or call a threshold “emergence” without a preregistered discontinuity test. |
| [Breaking through the learning plateaus of in-context learning in Transformer](https://proceedings.mlr.press/v235/fu24h.html) | ICML 2024 | Operationally separate immutable checkpoint information from randomized context support: compare the zero-context baseline with within-checkpoint context contrasts. | Its training-plateau explanation and training remedies are out of scope; the two-component language is a design aid, not an identified decomposition of our models. |
| [A General Theory for Compositional Generalization](https://arxiv.org/abs/2405.11743) | arXiv preprint, 2024 | Use its no-free-lunch perspective to reject a universal provenance or composition law and to state the task assumptions that make each rewrite comparison meaningful. | The theory does not validate the present additive null or any specific ToM mechanism. |
| [On the Statistical Mechanisms of Distributional Compositional Generalization](https://proceedings.mlr.press/v267/fu25j.html) | ICML 2025 | Separate lack of candidate/source information from incompatibility between checkpoint and rewrite/composition rule; estimate checkpoint × operator interactions rather than pooling them away. | Its learning-algorithm generalization bounds are not directly estimands for an off-the-shelf checkpoint. |
| [How Do In-Context Examples Affect Compositional Generalization?](https://aclanthology.org/2023.acl-long.618/) | ACL 2023; Nanning Zheng is a coauthor | Manipulate structural similarity, diversity, and single-example complexity of demonstrations while holding the queried world and answer candidates fixed. Require source-relation coverage rather than mere lexical overlap. | The paper studies semantic-parsing composition. Its preferred demonstration properties are hypotheses for ToM source competition, not facts that can be imported unchanged. |
| [Skill-Based Few-Shot Selection for In-Context Learning](https://aclanthology.org/2023.emnlp-main.831/) | EMNLP 2023; Nanning Zheng is a coauthor | Add a no-training structural-retrieval baseline: select demonstrations by annotated source-relation skill and compare it with surface-similarity, random, and token-budget-matched selection. | Generated skill descriptions can leak the answer or add task information. Freeze descriptions independently of model outputs and audit leakage before scoring. |
| [Make Your LLM Fully Utilize the Context](https://proceedings.neurips.cc/paper_files/paper/2024/hash/71c3451f6cd6a4f82bb822db25cea4fd-Abstract.html) | NeurIPS 2024; Nanning Zheng is a coauthor | Treat evidence position and multi-segment integration as nuisance factors: place the same source fact early, middle, and late, and distinguish retrieval failure from source-selection failure. | The paper's remedy is additional training, which this project excludes. We transfer only the diagnostic factors to frozen checkpoints. |
| [Learning Algebraic Recombination for Compositional Generalization](https://aclanthology.org/2021.findings-acl.97/) | Findings of ACL-IJCNLP 2021; Nanning Zheng is a coauthor | Construct held-out recursive source structures from familiar primitives and test whether rewrite and provenance effects survive depth and structural recombination. | The trained architecture and its performance are not baselines for this fixed-checkpoint study; only the algebraic split logic is reused. |
| [Overcoming the Weakest-Link Effect in LLM-Driven Program Optimization via Heterogeneous Edit Recombination](https://arxiv.org/abs/2607.28947) | arXiv preprint, 2026; Jingwen Fu and Nanning Zheng are coauthors; method-adjacent rather than linguistic evidence | Use its atomic-versus-compound diagnostic logic to enumerate typed competitor subsets and identify which added source type changes the evaluator's winner. | Offline addition to the scored maximum is an evaluator audit, not evidence that the model saw or reacted to a choice set. Contextual choice-set claims require candidates to be exposed in the prompt and rescored with balanced order. |

`How does representation impact in-context learning: An exploration on a
synthetic task` is the early title attached to arXiv:2309.06054. That record was
revised and published as *Breaking through the learning plateaus of in-context
learning in Transformer*. It is one evidence source, not an independent
replication, and must be cited only once in any evidence count.

The resulting fixed-checkpoint factorial has three independently randomized
axes: **world/source state**, **language representation**, and **contextual task
support**. Candidate identities and the intended answer remain fixed. This
turns the “language shapes schema” idea into a falsifiable measurement question:
does a representation change the exact full-set winner, and does the nominated
causal explanation predict that change on a held-out representation? It neither
requires nor permits pre-training, continued pre-training, fine-tuning, or
weight editing.

The added NLP studies sharpen contextual task support into four preregistered
properties: **source-relation coverage**, **structural rather than surface
match**, **demonstration diversity/complexity**, and **evidence position**. They
do not justify a large Cartesian prompt sweep. Use two bounded blocks: a
representation × task-description block, and a demonstration-structure ×
position block. Lexical family, candidate order, token budget, and world are
paired or randomized within block. The decisive question is whether these
factors predict the exact full-set winner and whether a nominated causal
component transfers to a held-out lexical/representation family—not whether a
prompt variant raises mean accuracy.

On the preregistered Block 6A subset, add a no-description sentinel and cross it
with 0/1/2/4 demonstrations. This permits the specific falsifier suggested by
the task-description work: a partially informative description can be worse
than no description if it suppresses use of otherwise diagnostic context. The
contrast remains an inference-time interaction; no information threshold or
training-stage emergence claim is imported.

## Priority order for the ACL 2027 project

### Tier A — changes the core estimand

1. `2609.35686` — exact model-error reproduction.
2. `2610.18610` and `2609.32809` — candidate expansion/scale competitors that
   force provenance- and position-controlled novelty.
3. `2610.22632`, `2610.17444`, `2610.31060`, and `2610.34759` — interface and
   belief-to-action gaps that force item-level predictive and action validity.
4. `2611.16662` and `2610.36824` — evidence sufficiency and admissibility.
5. `2609.29781`, `2610.22655`, and `2611.20371` — localization, probe
   identifiability, and intervention faithfulness.

### Tier B — determines validity controls

6. `2611.18514` and `2609.15533` — format-only and semantic-rewrite stability.
7. `2608.10172` and `2609.39078` — identifiability and geometry limits.
8. `2609.03148` — contextual conflict and evidence-order confounding.
9. `2610.15836` — fixed-checkpoint hypotheses about graded relations,
   permutation-null geometry, and context-implied regrouping only.
10. `2610.19907`, `2610.24521`, and `2609.24379` — basis comparison and
   neuron/circuit dissociation.

### Tier C — governs claim language and automation

11. `2611.08438`, `2611.14483`, and `2611.00420` — evidence ladder,
    inferential discipline, and limits of agent-generated explanations.
12. The two Goodfire pieces — high-value hypotheses and methods, explicitly
    labeled by source type and transfer boundary.

## Literature-driven exclusions

- No claim that source types are linearly or causally represented merely
  because a probe decodes them.
- No arbitrary FFT of activation coordinates or prompt positions as a
  "spectral mechanism."
- No cross-architecture neuron weight transplantation.
- No post-hoc naming of a few high-attribution neurons as a unique circuit.
- No use of agent/LLM descriptions as validation data.
- No pooled circuit-fidelity score that hides failure to reproduce wrong
  answers.
- No pre-training, continued pre-training, fine-tuning, LoRA, or model-size ×
  exposure experiment. Pre-training studies may motivate fixed-checkpoint
  hypotheses but cannot expand this project's empirical scope.

## Standing update rule

Repeat the arXiv search at each preregistration freeze. Add only work that
changes an estimand, control, falsifier, or interpretation boundary; general
surveys and application papers should not expand the experimental scope by
default.
