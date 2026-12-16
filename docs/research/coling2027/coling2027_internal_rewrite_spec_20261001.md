# COLING internal rewrite specification

This is a research-only blueprint. It does not edit, compile, or inspect the paper or a submission package.

## Publication spine

- Publishable advantage: A typed source-identifiability audit reveals systematic wrong-source capture that binary belief-versus-reality accuracy labels as correct, with robustness separated cleanly from checkpoint-sensitive linguistic topology.
- Mother object: typed epistemic-source identifiability at the answer interface.
- Field tension: binary correctness can hide which epistemic source actually wins.
- Strongest surviving rival: The apparent gap is only an answer-token or explicit instruction/query conflict artifact. Exact cyclic label balance and the query-aligned control directly weaken this rival, while fixed two-token scoring and two wordpiece-disjoint Mistral vocabularies show that the gap survives interface changes even though its magnitude remains vocabulary-sensitive. A frozen 1.5x odds-margin audit further shows that exact or near ties cannot fully explain the wrong-source winners.
- Working body budget: 8.0 pages; this is an internal planning budget, not a verified venue rule.

## Section blueprint

| Section | Pages | Proof duty | Evidence traces | Exact non-claim |
|---|---:|---|---|---|
| Abstract | 0.35 | Problem -> metric blind spot -> typed-source audit -> strongest bounded result -> consequence. | T04;T05;T06;T07;T08;T09;T14;T19;T21;T23;T25;T26 | No prevalence, independent-family universality, or internal mechanism claim. |
| Introduction | 1.25 | Establish the field tension, define the missing typed-source object, state the contribution and reviewer payoff. | T04;T05;T06;T07;T21 | Do not sell synthetic linguistic effects as human psycholinguistic laws. |
| Method | 1.50 | Define four typed sources, binary versus typed decisions, hidden wrong-source capture, controlled constructions, and world-level inference. | T12 | Construction invariance is not lexical isolation or naturalistic representativeness. |
| Results | 3.00 | Validate the measurement contribution first; then show label, query, and interface robustness; finally delimit topology transport. | T01;T02;T03;T04;T05;T06;T07;T08;T09;T10;T11;T13;T14;T15;T16;T17;T18;T19;T20;T21;T22;T23;T24;T25;T26 | Measurement robustness does not imply topology invariance or causal source selection. |
| Related Work | 0.75 | Differentiate typed source identifiability from generic belief accuracy, source preference, calibration, and hidden-state mechanism work. | none | No novelty claim broader than typed epistemic-role identifiability. |
| Discussion and Conclusion | 1.15 | State the bounded consequence, strongest rival explanation, checkpoint boundary, limitations, and reusable evaluation recommendation. | T10;T11;T12;T13;T15;T20;T21;T22;T23;T24;T25;T26 | No arbitrary-vocabulary, natural-language prevalence, causal training, or internal circuit conclusion. |

## Display plan

| Display | Status | Placement | Argumentative job | Traces |
|---|---|---|---|---|
| D1 | rendered_validated | main | Show one binary-correct case in which another typed source outranks queried belief. | T23 |
| D2 | rendered_validated | main | Establish that hidden wrong-source capture stays positive under exact label balance, query alignment, and complete-sequence scoring. | T04;T05;T06;T07;T08;T09;T14;T19;T21;T23;T25 |
| D3 | rendered_validated | main | Contrast stable measurement failure with axis- and checkpoint-sensitive linguistic geometry. | T11;T15;T18;T20;T22;T24 |
| D4 | rendered_validated | main_or_compact_appendix | Show the behavioral Instruct/Base separation while blocking causal instruction-tuning language. | T16;T17 |
| D5 | rendered_validated | appendix | Document invariant task semantics, lack of exact description-length matches, and leave-one-world-out stability. | T12;T13 |

## Evidence placement

| Evidence block | Destination | Reason | Traces |
|---|---|---|---|
| independent typed-topology replication | main_secondary | supports bounded language-form sensitivity | T01;T02;T03 |
| matched Instruct/Base comparisons | main_compact_or_appendix | important checkpoint boundary but not the lead contribution | T16;T17 |
| small-scale checkpoint sweeps | appendix | bounds transport without carrying the main claim | T19;T20 |
| Llama topology replication | main_boundary | directly prevents cross-family topology overclaim | T11 |
| exact cyclic label balance | main_primary | strongest prospective answer-label control | T04;T05 |
| query-aligned control | main_primary | rules out dependence on explicit instruction/query conflict | T06;T07 |
| Llama complete-sequence scoring | main_primary | independent-architecture fixed-interface replication | T09;T10;T11 |
| DeepSeek complete-sequence scoring | main_boundary | additional checkpoint replication plus negation-direction reversal | T14;T15 |
| Mistral complete-sequence scoring | main_primary_and_boundary | independent-architecture measurement replication with topology reversal boundary | T21;T22 |
| Mistral second lexical profile | main_primary_and_boundary | wordpiece-disjoint vocabulary replication with magnitude and topology sensitivity | T23;T24;T25 |
| wrong-source positive-margin audit | appendix_or_main_secondary | rules out exact or near ties as a complete explanation of the measurement gap | T26 |
| activation intervention line | demote_or_delete | does not identify an internal causal mechanism | none |
| run chronology and governance language | delete | not reader-facing scientific argument | none |

## Exact non-claims

- No universal model-family or human psycholinguistic law.
- No natural-language prevalence estimate.
- No arbitrary-vocabulary invariance claim.
- No causal instruction-tuning or distillation effect.
- No internal causal source-selection mechanism or circuit.
- No complete lexical isolation; task semantics are invariant but description length is not exactly matched.

## Recommended reader-facing sentences

- **Abstract:** Binary belief-versus-reality evaluation can mark an answer correct even when a competing epistemic source receives higher probability.
- **Introduction:** The central evaluation question is not only whether a model separates belief from reality, but whether it assigns the answer to the epistemic source requested by the query.
- **Method:** We compare the queried belief against reality, another agent, and an object distractor, revealing failures that a belief-versus-reality score cannot distinguish.
- **Results:** Across balanced labels, query-aligned instructions, and complete sequence scoring, binary evaluation continues to conceal typed wrong-source winners, whereas linguistic interaction geometry does not transport uniformly.
- **Related Work:** Our contribution is a typed answer-interface audit that distinguishes epistemic sources hidden inside otherwise correct belief judgments.
- **Discussion and Conclusion:** The evidence supports source-aware behavioral evaluation, while leaving open how models implement source selection internally and how often the phenomenon appears in natural interaction.

## Trace resolution

All 26 referenced trace IDs resolve in `results/coling2027/numeric_trace_registry_20261001/numeric_trace_registry.csv`.
