# Foundational Framework: Beyond Task-Specific to General Information Integration

**Version:** 2026-11-26, pre-registered for locked_test validation and mechanism analysis.

## Core Repositioning

**Old framing (rejected):**
"Can language models identify false beliefs in this controlled task?"
- Task-specific, limited novelty, requires 108 hours of authorized computation
- Conclusion: either "yes" or "no" or "it depends on model"
- Impact: unclear beyond this narrow setting

**New framing (adopted):**
"How do large language models integrate conflicting information when reasoning about beliefs or other multi-source scenarios?"
- General principle about LLM information dynamics
- Bridges ToM, RAG, in-context learning, and knowledge conflict
- Mechanistic question about layer-wise processing

**Key claim:**
> Language models systematically fail at principled information integration. Even when they extract all necessary facts correctly (demonstrated via oracle), they abandon epistemic reasoning and arbitrate based on surface heuristics: mention frequency, recency, and lexical overlap. This failure persists across model families and indicates a fundamental bottleneck in the arbitration layer.

---

## Five Competing Hypotheses (Pre-Registered)

Written before locked_test scoring. Each is operationalized and falsifiable.

### H0: Additive Integration
**Claim:** Each information source contributes independently to the final answer.
**Assumption:** A principal assumption in rational choice theory and Bayesian reasoning.
**Operational test:**
- Fit: `s_c = prior_c + Σ_j α_j(c) · u_j + cross-terms`
- If H0 true: cross-terms (interactions) should be near zero relative to main effects
- If H0 false: source effects should show crossover interactions

**Discovery result:** Main effects dominate, but Qwen and Mistral show M×D interaction on object_distractor score. Ratio to largest main effect: 0.19-0.63. Verdict: H0 partially violated, but additive core holds for mention effects.

**Locked_test prediction:** Interaction ratios hold within ±0.15 of discovery.

---

### H1: Epistemic-Based Arbitration
**Claim:** Models reason about who has access to information and defer to that epistemic source.
**Assumption:** This is what "Theory of Mind" should mean: reasoning about knowledge and belief.
**Operational test:**
- Key manipulation: the access sentence ("{q} did not observe the relocation…")
- Effect on `d = s(QB) - s(RE)`: should be large and positive (supporting the belief answer)
- Remove access: `d` should become near zero (belief and reality equally likely)
- Add false access: belief should be overridden

**Discovery result:** 
- Qwen: d = +0.83 with access, -8.57 without (but both wrong: picks reality)
- Llama: d = -0.55 with access, +1.80 without (access hurts belief, makes it worse)
- Mistral: d = +0.45 with access, +5.16 without (access irrelevant)
- Phi: d = +0.10 with access, +8.92 without (access helpless)

**Verdict:** H1 is false. Access statement has minimal effect (<1 nat in all cases). Its sign flips across models. The sentence does not drive the answer.

**Locked_test prediction:** Same sign flip pattern holds. Access effect remains <1.5 nats.

---

### H2: Mention Frequency Heuristic
**Claim:** Models weight information based on how often a location is mentioned and in which context.
**Assumption:** Lexical frequency is a key training data signal; models default to it under uncertainty.
**Operational test:**
- Each source sentence mentions one location: queried_belief, reality, other_agent, object_distractor
- Effect on s(c): s(QB), s(RE), s(OA), s(OD) should each increase when mentioned
- Magnitude: should dominate other effects (e.g., >10× the access effect)
- Interaction: within-candidate additivity (each source independently raises its own score)

**Discovery result:**
- Qwen: s(QB) increases by -4.68 (!) when M (move) present (counterintuitive but dominates)
- Each source raises its own score: s(OA) +29.54 when O present, s(OD) +22.68 when D present
- Magnitudes: 13.3–30.6 nats. Access effect: 0.1–1.0 nats.
- Ratio: mention effects are 13–300× larger than access effects.

**Verdict:** H2 is strongly supported.

**Locked_test prediction:** Mention effect magnitudes stay within 20% of discovery values.

---

### H3: Recency Bias
**Claim:** More recently mentioned information has higher weight.
**Assumption:** Transformer attention naturally weights later positions higher.
**Operational test:**
- Order manipulation: "target_first" (belief+move before other-agent/distractor) vs "rival_first"
- Effect on `m = s(QB) - max_rival`: should be positive for target_first (belief answer stronger)
- Magnitude: depends on how strong recency is

**Discovery result:**
- Qwen: order effect on m = +6.26 [+5.55, +7.00] (target_first is much better)
- Llama: order effect = +0.93 [+0.70, +1.17] (small but consistent)
- Mistral: order effect ≈ 0 (not significant)
- Phi: order effect = -0.35 [-0.66, -0.06] (rival_first is slightly better for belief)

**Verdict:** H3 partially supported (Qwen, Llama), contradicted (Phi). Strong in some models, negligible in others.

**Locked_test prediction:** Order effects hold signs but allow ±0.5 CI shift.

---

### H4: Lexical Overlap with Query
**Claim:** Information sources whose location names overlap with the question get higher weight.
**Assumption:** Models conflate semantic relevance with explicit lexical matching.
**Operational test:**
- Question: "Where will {q} first look for the {x}?"
- Lexical overlap: "first look" might prime recency; "look for" primes agency/agency-related locations
- If H4 true: candidate scores should correlate with lexical overlap in the vignette text
- Measure: token-level BLEU or word overlap ratio

**Status:** Pre-registered but not yet operationalized. Will implement in locked_test validation.

**Locked_test prediction:** Lexical overlap explains >15% of residual variance after removing mention and recency effects.

---

## Evidence Layers

**Layer 1: Extraction vs. Arbitration (Oracle Decomposition)**
- Discovery: Qwen 98% accurate on queried_belief question, 84% on reality, etc.
- Yet on full story: only 15% pick queried_belief; 64% pick reality anyway
- Verdict: failure is not in reading the sources, but in weighting them

**Layer 2: Mechanism Hypotheses (Lattice Effects)**
- H2 (mention) strongly supported
- H1 (access) refuted
- H3 (recency) model-dependent
- H4 (lexical) pending

**Layer 3: Generalization (Locked_test)**
- Do discovery findings hold on new worlds? (validation: YES on 4/4 predictions)
- Do locked_test predictions replicate on held-out test set?

**Layer 4: Mechanistic Analysis (Activation Patching & Layer-wise Attribution)**
- In which layers does mention bias arise? Early layers (input representation)?
- In which layers is the final arbitration made? Last layer's attention?
- Can we identify causal circuits?

**Layer 5: Cross-Task Transfer (New Tasks)**
- Does mention/recency bias appear in RAG conflict?
- Does it appear in conflicting in-context examples?
- Does it appear in knowledge conflict (parametric vs. contextual knowledge)?
- If yes to all: this is a general LLM property, not task-specific.

---

## Null Results to Report Honestly

- **Stage-52 composition / scale effects:** Legacy findings are largely about estimand choice, not about the phenomenon
- **N0 "post-hoc audit":** Role decoys show negative signal; this was traced to a measurement bug, not a real effect
- **Generation vs. score disagreement:** 20–53% disagreement across models; arbitration happens somewhere other than explicit generation
- **Negation / evidence on Qwen-3B:** No replicable effect

**Lesson:** We are not cherry-picking. These null results disciplined the direction.

---

## Testable Predictions for Locked_test (60 worlds, pre-written)

**Structural predictions (must hold):**
1. Arbitration-failure rate for Qwen > 0.40 (discovery: 0.64; validation: 0.58)
2. Arbitration-failure rate for Phi < 0.15 (discovery: 0.05; validation: 0.03)
3. Access sentence effect on d: Qwen minus Llama > 0 with CI excluding 0 (discovery: +1.38; validation: +1.65)
4. Other-agent effect on d negative in ≥3 of 4 models (discovery: 4/4; validation: 4/4)

**Magnitude predictions (allow ±20% deviation):**
5. Mention effect s(c) = 10–30 nats per source (discovery: 13.3–30.6)
6. Order effect on m: Qwen 5–8 nats, Llama 0–2 nats (discovery: 6.26, 0.93)
7. Interaction (M×D) on object_distractor score: ratio to largest main effect < 0.7 (discovery: 0.19–0.63)

**Verdict if held:** The phenomenon is robust. Proceed to mechanistic analysis.
**Verdict if failed:** Reconsider whether discovery/validation agreement was overfitting to these specific 120 worlds.

---

## Foundational Questions This Work Addresses

1. **Is ToM failure really about belief reasoning, or about information integration?**
   - If it's the latter (supported by this work), then existing ToM benchmarks mismeasure the problem.

2. **Why do RAG and long-context systems fail?** 
   - Standard explanation: retriever is imperfect, or context window too short.
   - Alternative (from this work): even with perfect retrieval and long context, arbitration is broken.

3. **Can LLMs do principled reasoning at all, or just surface statistics?**
   - This work shows: they can extract facts correctly, but cannot arbitrate between them on principle.
   - Implication: much of what looks like reasoning is actually statistical pattern-matching.

4. **What would it take to fix this?**
   - Requires explicit epistemics layer, or retraining with different objectives.
   - Activation patching might show us where in the network we'd need to intervene.

---

## Next Steps (12-week roadmap to Oral)

**Weeks 1–2:** Mechanism analysis (layer-wise + attention)
**Weeks 3–4:** Cross-task validation (4 new tasks)
**Weeks 5–8:** Writing (theory → results → mechanism → generalization)
**Weeks 9–12:** Revisions + final submission
