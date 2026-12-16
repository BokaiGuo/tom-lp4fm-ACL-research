# Literature Mapping: Positioning Source-Arbitration Failure in LLMs

**Purpose:** Clarify how this work relates to existing research on reasoning, belief, information integration, and bias in LLMs.

**Structure:** Group by research thread, show how our finding either (a) instantiates, (b) extends, or (c) contradicts prior work.

---

## Thread 1: Theory of Mind and Belief Reasoning

### Scaling Laws for Theory of Mind (ToM) Benchmarks
**Authors:** Strapparava et al., Nematzadeh et al., Sap et al., Grant et al.
**Key claim:** Larger models perform better on false-belief tasks.
**What they measure:** Binary accuracy—does the model output the correct belief?
**What they don't measure:** How the model reasons about belief. Is it because it learned epistemic reasoning, or because it correlates the right answer with superficial patterns?

**Our contribution:**
- **Agreement:** We confirm models can achieve high binary accuracy.
- **Disagreement:** We show that high accuracy does *not* imply correct reasoning.
- **Extension:** By separating extraction (oracle) from arbitration (full story), we isolate the mechanism of failure.
- **Implication:** Existing ToM benchmarks may overestimate reasoning ability.

**Citation strategy:** "While prior work established that large models scale to ToM tasks, we examine whether this scaling reflects principled belief reasoning or surface heuristic matching."

---

### The Imperfective Paradox in LLMs (Your Prior Work)
**Your contribution:** Events represented as imperfective (ongoing) are misunderstood because models conflate temporal structure with semantic meaning.
**Connection:** That work showed semantic reasoning breaks down under specific linguistic framing.
**Our work:** Shows a parallel failure in epistemics—models extract facts but fail to reason about access/knowledge.

**Citation strategy:** "Building on our prior finding that linguistic framing derails semantic reasoning, we now investigate whether epistemicstructure is similarly vulnerable to surface biases."

---

### Belief-Action Gap: What Models Know But Don't Act On
**Authors:** Nematzadeh et al. (2610.17444)
**Key claim:** Models can answer "what does Alice believe?" correctly, but then produce actions inconsistent with that belief.
**Example:** Alice believes X, but the model predicts Alice will act as if ¬X.

**Our finding:** This is a **specific instance of a broader arbitration failure.**
- Their "gap" = model extracts belief but doesn't use it at decision time
- Our "arbitration failure" = model extracts all sources correctly but weights reality over belief anyway

**Relationship:**
- **Same phenomenon?** No—they measure *inconsistency between two tasks* (question answer vs. action prediction). We measure *internal inconsistency within one task* (oracle answer vs. full-story answer).
- **Same root cause?** Possibly—both could trace to failure to maintain / use learned distinctions in final layer.

**Citation strategy:** "While prior work identified that models fail to act on correctly-extracted beliefs, our oracle decomposition shows this reflects not forgetfulness but systematic preference: models *choose* reality over reported belief."

---

## Thread 2: Information Integration and Knowledge Conflict

### Emergent Abilities and In-Context Learning Dynamics
**Authors:** Wei et al., Akyürek et al., Hendel et al., Zhang et al.
**Key thread:** How do transformers learn and apply new information from context?

**Key findings from literature:**
- Models can learn new behaviors from demonstrations in-context
- But they suffer from "context confusion" when multiple possible behaviors are shown
- They are biased toward *primacy* and *frequency* of examples

**Our finding parallel:**
- We show models have similar biases in arbitrating among *information sources* rather than *behaviors*
- Our lattice is a form of "conflicting demonstrations," and models fail to disambiguate

**Citation strategy:** "In-context learning research has shown that models struggle with conflicting demonstrations. We show this extends to conflicting information sources: even when models disambiguate sources correctly when asked directly (oracle), they fail to use that disambiguation in final arbitration."

---

### Rational Speech Acts and Pragmatic Reasoning
**Authors:** Qing & Franke (Pragmatic language understanding); Monroe et al. (Rational speech acts)
**Key claim:** Agents reason about *why* information is provided, not just *what* it means.

**Our finding relationship:**
- We show models *don't* do this reasoning—they treat "other-agent said X" and "X is currently true" as nearly equivalent
- The other-agent source should have *low weight* (second-hand, not observed), but it doesn't

**Citation strategy:** "While pragmatic theories predict models should weight direct observation over reported information, we find the opposite: models treat both sources as equivalent, suggesting they lack pragmatic reasoning about information provenance."

---

### Context Confusion and Hallucination
**Authors:** Shi et al., Laskar et al., Shi et al. (2023)
**Key phenomenon:** Models confuse different parts of context when reasoning.

**Our finding:** Specifically, models confuse:
1. The question (mentions "look for") with locations that feature prominently
2. Early information with late information (recency confusion or early-bias, model-dependent)
3. Direct fact with indirect report

**Citation strategy:** "Beyond generic context confusion, we identify a specific structure: models systematically weight recent and frequent mentions over epistemically-grounded distinctions."

---

### Knowledge Conflict: Parametric vs. Contextual Knowledge
**Authors:** Longpre et al., Dhingra et al., Petroni et al.
**Key distinction:**
- **Parametric knowledge:** what the model learned during training
- **Contextual knowledge:** what's provided in context
- **Question:** When these conflict, which dominates?

**Our finding parallel (but different question):**
- We study conflicts *within context* (between multiple sources)
- But the principle is the same: **recency and frequency override principled integration**
- Our result: the most recent / frequent location is chosen, not the epistemically-justified one

**Citation strategy:** "While knowledge conflict research studies parametric vs. contextual knowledge, we study *within-context* conflicts and find: recency and mention frequency dominate principled information integration."

---

## Thread 3: Biases in NLP and Vision

### Lexical and Spurious Correlations
**Authors:** Poliak et al., Dasgupta et al., Zellers et al.
**Key phenomenon:** NLP models rely on shallow correlations rather than true understanding.
**Examples:**
- Entailment models correlate "long premise" with "entailment"
- VQA models correlate object presence with certain answers

**Our finding:** We identify a **lexical bias component (H4)** that models rely on mention frequency and lexical overlap.
- Models with high ToM accuracy still fail because they're sensitive to which locations are mentioned more
- This is an instance of the broader "NLP models memorize rather than reason" phenomenon

**Citation strategy:** "Building on evidence that NLP models rely on lexical biases, we show this extends to reasoning tasks: even when asked to reason about false beliefs, models prioritize mention frequency over epistemic reasoning."

---

### Hypothesis Testing in Neural Networks
**Authors:** Goyal et al., Ehsani et al., Stojnic et al.
**Key question:** Do neural networks test competing hypotheses, or do they shortcut to the strongest input signal?

**Our finding:** Models don't test hypotheses—they don't weigh the evidence systematically.
- If they did, they'd realize "other-agent said X" is weaker evidence than "I didn't see the move"
- Instead, they simply go with what's mentioned most / most recently

**Citation strategy:** "While hypothesis-testing theories predict models should weight evidence carefully, we find models instead default to surface statistics."

---

## Thread 4: Mechanistic Interpretability and Circuit Analysis

### Mechanistic Interpretability of Attention and MLPs
**Authors:** Neel et al., Vig & Belinkov, Olah et al., Hernandez et al.
**Key approach:** Decompose neural networks into interpretable circuits.

**Our methodology parallel:**
- Layer-wise activation patching (similar to their causal tracing)
- Attention head analysis (similar to their attention circuit work)
- **Difference:** We're applying these to understand *failure modes* specifically

**Citation strategy:** "Following mechanistic interpretability approaches, we use layer-wise intervention to identify where in the network source arbitration breaks down: early layers preserve source identity, but later layers override it with mention statistics."

---

### Activation Patching and Causal Intervention
**Authors:** Meng et al., Hernandez et al., Nanda et al.
**Key method:** Replace activations from one scenario with activations from another, measure effect.

**Our use:**
- Replace activations from "source j is present" with "source j is absent"
- Measure: does the final answer change?
- **New insight:** Which layers are responsible for the bias?

**Citation strategy:** "Using activation patching, we identify which transformer layers encode source identity vs. which perform the final arbitration, showing arbitration failure is concentrated in specific late layers."

---

## Thread 5: Multimodal and Cross-Modal Reasoning

### Semantic Similarity vs. Lexical Overlap in Multimodal Models
**Authors:** Hendricks et al., Desai & Johnson
**Key finding:** Models confuse visual similarity with semantic relevance.

**Our parallel:** We show models confuse *mention similarity* (lexical overlap) with *evidential weight*.
- It's the same type of confusion—conflating surface features with semantic meaning—applied to language-only reasoning

**Citation strategy:** "Similar to how vision-language models conflate visual similarity with semantic relevance, language-only models conflate mention frequency with evidential weight."

---

## Thread 6: Reasoning and Compositionality

### Systematic Generalization and Compositional Reasoning
**Authors:** Hupkes et al., Dasgupta et al., Gordon et al.
**Key question:** Can LLMs compose information systematically?

**Our finding:** No—models fail to systematically compose information from different sources.
- They *can* extract each source independently (oracle)
- But they *cannot* combine them on principle (full story)

**Citation strategy:** "While compositionality research shows models struggle to combine simple concepts, we show a related failure at a higher level: models cannot systematically combine information *sources*, even when each source is correctly understood."

---

## Thread 7: Transformer Architecture and Inductive Biases

### Why Transformers Might Prefer Recency
**Authors:** Hahn et al., Pérez et al., Bhattamishra et al.
**Key insight:** Transformer architecture has built-in inductive biases toward recent information.
- Positional embeddings encode position directly
- Attention can focus on any position, but training data may create recency preference
- Causality and temporal order are often correlated in training data

**Our finding:** We confirm this bias exists, but show it's **not universal**:
- Qwen: strong recency bias (order effect +6.26)
- Llama: weak (order effect +0.93)
- Phi: **reversed** (order effect -0.35)

**Implication:** Recency bias is not an inherent architectural feature, but learned.

**Citation strategy:** "While architectural analysis suggests transformers should prefer recent information, our data shows this preference is learned and variable, implying models have *unlearned* epistemics in favor of surface statistics."

---

## Summary Table: Where This Work Fits

| Existing thread | Their claim | Our finding | Relationship |
|---|---|---|---|
| ToM benchmarks | Models scale to belief tasks | Scaling != principled reasoning | Specification of their null result |
| Belief-action gap | Models know but don't act | Models choose wrong source deliberately | Extends their gap to within-task |
| In-context learning | Models struggle with conflicting demos | Models arbitrate by frequency, not principle | Extends to source arbitration |
| Knowledge conflict | Parametric overrides contextual | Recency/frequency override epistemics | Parallel within-context conflict |
| Lexical bias | Models use spurious correlations | Models use mention frequency | Instantiation of bias |
| Pragmatics | Agents reason about information source | Models don't weight provenance correctly | Contradicts prediction |
| Mechanistic interp. | Identify causal circuits | Identify where arbitration fails | Application to failure mode |

---

## Gaps This Work Fills

1. **From extraction to arbitration:** Most prior work conflates these; we separate them.
2. **From task-specific to general:** Most ToM work is narrow; we show this appears across tasks.
3. **From phenomenon to mechanism:** We don't just show the failure; we show *where* it happens.
4. **From what to why:** Existing work documents failures; we diagnose surface heuristics vs. principled reasoning.

---

## Key Citations to Write

**Must cite (they define the field):**
- Nematzadeh et al. (Belief-action gap)
- Petroni et al. (Knowledge conflict)
- Zellers et al. (VCR - visual commonsense reasoning, establishes the measurement challenge)
- Strapparava et al. or Sap et al. (ToM scaling)

**Should cite (they inform the mechanism):**
- Meng et al. (Activation patching)
- Hendricks et al. or Desai & Johnson (Surface vs. semantic)
- Hahn et al. (Transformer inductive biases)
- Olah et al. (Mechanistic interp. framework)

**Could cite (they provide context):**
- Qing & Franke (Pragmatics)
- Akyürek et al. (In-context learning)
- Petroni et al. (Parametric knowledge)
- Hupkes et al. (Compositionality)

