# COLING 2027 novelty landscape and claim boundary

## Verdict

The broad claims "language changes belief behavior" and "models prefer some
sources over others" are not novel in 2026. The closest literature already
covers linguistic expressions of belief, large-sample false-belief behavior,
causal steering of explicit mental-state cues, and credibility-based source
preferences.

The defensible, search-bounded distinction is narrower:

> We measure whether a query-specified epistemic role wins against three typed
> competitors---reality, another agent, and an object-linked distractor---and
> show that ordinary binary correctness can conceal the wrong typed winner. We
> then test how controlled construction packages interact with role, object,
> and joint conflict topology under fixed event semantics.

This is a local differentiation against the audited papers, not a proof of
priority over all literature.

## Closest 2026 work

| Work | What it measures | Why it is close | What remains different here |
|---|---|---|---|
| Schuster et al., *Whose Facts Win?* (arXiv:2601.03746) | Which of two conflicting RAG-style facts gains probability when attributed to government, newspaper, social-media, or person sources; 13 open-weight LMs | It explicitly studies source preference under controlled knowledge conflicts | Its sources are credibility-bearing message producers. Ours are mutually exclusive epistemic roles in one event scaffold, with a query-specified correct source and a four-way typed winner. |
| Du et al., *It's Not What You Say, It's How You Say It* (arXiv:2607.18232) | Context-following rate for 17 expression-of-belief types under context-versus-parametric-memory conflict; 16 retained LLMs | It directly studies linguistic form, evidentiality, stance, and tone in belief expressions | Its response taxonomy is context versus memory (with other responses excluded from the denominator). Ours tests queried belief versus reality, other agent, and object distractor, plus topology interactions. |
| Trott et al., *Language Statistics and False Belief Reasoning* (arXiv:2602.16085) | Start-minus-end location log odds across true/false belief and explicit/implicit knowledge cues; 41 open-weight LMs and human comparison | It is the strongest model-family coverage for language-cued false-belief behavior | It remains a binary location contrast aimed partly at human psychometric explanation. Ours does not claim human ToM and instead asks which typed source wins within the answer interface. |
| Kouwenhoven et al., *Traces of Social Competence* (arXiv:2603.04161) | False-belief completion under explicit `thinks` versus implicit action cues; 17 variants; Bayesian regression and think-vector steering | It shows language-form effects and offers stronger internal causal evidence | Its outcome is binary start/end on 12 scenarios. Its mechanism claim must not be borrowed: our evidence is behavioral only, but has a richer typed source taxonomy and source-identifiability analysis. |

## Additional antecedents

- Wan et al., *What Evidence Do Language Models Find Convincing?*
  (arXiv:2402.11782; ACL 2024) studies which retrieved evidence features sway
  answers to contentious questions. It is an evidence-selection antecedent, not
  a typed agent-role measurement.
- Jung et al., *Perceptions to Beliefs* (arXiv:2407.06004) separates perception
  inference from perception-to-belief inference and improves benchmark accuracy.
  It prevents a claim that we are the first to decompose false-belief errors in
  general.
- Pi et al., *SCALPEL* (arXiv:2406.14737) uses incremental task changes to
  diagnose failure on altered false-belief tasks. It motivates controlled
  diagnostics but does not use four typed answer sources.

## Measurement comparison

| Dimension | This project | Schuster et al. | Du et al. | Trott / Kouwenhoven |
|---|---|---|---|---|
| Correct source is specified by | final query's agent/object role | no epistemically correct source; credibility preference is studied | experimental context or parametric factual memory | true/false belief condition |
| Competing answers | belief, reality, other agent, object distractor | two conflicting table values | context fact, memory fact, other | start and end locations |
| Main diagnostic | queried-belief minus strongest typed competitor | source-attribution probability shift | context-following rate | start-minus-end log odds / binary accuracy |
| Hidden error exposed | binary-correct yet another typed source outranks belief | not the target | other outputs are excluded from CFR | binary score does not distinguish additional sources |
| Interaction design | role/object/joint conflict topology | source type and repetition | linguistic EoB categories | knowledge state x cue |
| Human cognition claim | explicitly blocked | none | none | central comparison or interpretation |
| Internal causality | explicitly blocked | behavioral | behavioral | Kouwenhoven adds steering evidence |

## Claim language

Allowed:

- "four-way typed answer-source identifiability";
- "query-specified epistemic-role correctness";
- "binary accuracy conceals typed wrong-source capture in the tested answer
  interface";
- "controlled construction-by-conflict-topology effects under fixed event
  semantics";
- "complementary to credibility-based source preference and context-versus-prior
  conflict work."

Blocked:

- "the first study of source preference";
- "the first demonstration that linguistic form changes model beliefs";
- "a general false-belief benchmark" or "human-like theory of mind";
- "internal causal source selection";
- "universal behavior across foundation-model families";
- any exhaustive priority claim based only on this search.

## Model-sample boundary

The audited neighboring papers cover 13, 16, 17, and 41 models. Our four
Instruct checkpoints and matched Base comparisons therefore cannot compete on
breadth. The paper's scientific value must rest on its measurement resolution,
same-world typed conflicts, and direct demonstration of hidden wrong-source
capture. Model-family breadth remains a limitation, and the Llama null is a
boundary result rather than evidence of transport.

## Search record

Searches covered arXiv `cs.CL` and `cs.AI` from 2023-01-01 through 2026-09-30,
using false-belief, theory-of-mind, expression-of-belief, knowledge-conflict,
source-preference, and evidence-convincing queries. Full methods were inspected
for the four closest 2026 papers rather than relying only on abstracts. The
machine-readable comparison is in
`results/coling2027/novelty_landscape_20260930/novelty_comparison.csv`; the exact
query record and claim boundary are in `search_record.json`.

