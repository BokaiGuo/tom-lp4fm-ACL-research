# Results (draft, submission form)

> **Internal status — delete before submission.** Evidence class
> `real_data_exploratory_pilot` / `real_data_exploratory_mechanistic_pilot`;
> `claim_eligible: false`. Every number below is copied from the saved scoring files and
> analysis outputs, not projected: behavioural cells from
> `results/acl2027/source_lattice_pilot_20261126/`, probe cells from
> `results/acl2027/move_probe_20261127/`, cross-task from
> `results/acl2027/crosstask_v2_20261127/analysis.json`, CIs from
> `analysis_four_models.json` (`main.<F>:d`). Rounding is to two decimals throughout.
> Table 3 was recomputed for every cell and split; the recomputation reproduces every
> previously tabulated value, so the new cells share the same code path.
>
> **Standing rule.** If a mechanism result ever lands, §4.7 is rewritten, not
> supplemented. No mechanism claim may enter this section without an intervention that
> passes a selectivity control.

---

## 4 Results

### 4.1 Design

Four instruction-tuned checkpoints (Qwen2.5-7B-instruct, Llama-3.2-3B-instruct,
Mistral-7B-v0.3-instruct, Phi-3.5-mini-instruct) are evaluated on a controlled
source-attribution scenario. In each world one agent places an object at one of four
locations; a second agent later moves it; the queried agent either observed the move or
did not. The belief question asks where the queried agent thinks the object is. The
correct answer is the queried agent's belief location whenever the queried agent did not
observe the move — a rule the record states explicitly rather than implies.

The record is rendered from four interchangeable prose sentences and scored under a
factorial design: the **move** sentence `M` (states the relocation and names the new
location), the **other-agent** sentence `O` (states where a third agent believes the
object is), the **object** sentence `D` (states where the object actually is, via a
nearby marker), and the **access** sentence `T` (states that the queried agent did not
observe the move). The placement sentence is always present, in both orders when a rival
is present, giving 29 prompts per world (3,480 total across splits). A no-record prior
prompt calibrates the candidate's surface preference.

Candidates are scored with a fixed suffix contract: the sum of continuation
log-probabilities of the candidate surface form plus the terminating newline, no length
normalisation, microbatch of one, raw prompt without a chat template. The predicted
answer is the argmax over the four candidates.

Three disjoint splits are used in sequence: 120 discovery worlds, 60 validation worlds,
180 locked-test worlds. The locked test was built and scored once, after all
predictions were written. Predictions P1–P5 were fixed before validation scoring and
again before the locked test; all five held, and none was revised afterwards.

Two follow-up arms test what the factorial result implies. A **move probe** varies the
move sentence alone while holding the world, the four candidates and the scoring
contract fixed. A **cross-task arm** moves from log-probability scoring to greedy
generation and tests whether the same surface heuristics govern answers in four
non-social tasks, plus a fifth task designed so that mention and correctness are
anti-correlated.

### 4.2 Models read every source and then fail to weight them

We first asked, for each source separately, a direct question ("Where did the queried
agent place it?", "Where is it now?", and corresponding questions for the other agent
and the object marker), and compared those answers to the belief answer on the same
record. A unit is a (world, order) pair on the full record. An **arbitration failure**
is a unit in which the model answers the direct source questions correctly and then
selects a source other than the queried agent's belief to answer the belief question.

**Table 1. Arbitration-failure rate (discovery / validation / locked test).**

| Model | Discovery (120) | Validation (60) | Locked test (180) |
|---|---|---|---|
| Qwen2.5-7B | 0.637 | 0.583 | 0.583 |
| Llama-3.2-3B | 0.333 | 0.183 | 0.303 |
| Mistral-7B | 0.108 | 0.175 | 0.081 |
| Phi-3.5-mini | 0.046 | 0.033 | 0.047 |

The failure is therefore not an extraction failure. In Qwen, 58% of locked-test units
answer four direct source questions correctly and then answer the belief question with
the wrong source; when it fails, the chosen source is usually the object's current
location rather than the queried agent's belief. The model-level ordering
(Qwen ≫ Llama > Mistral ≈ Phi) holds in all three splits, though Llama's rate moves
between splits (0.33, 0.18, 0.30) while the other three are stable.

This ordering is not a general competence ranking. Phi's low failure rate coexists with
the highest sensitivity to repetition in §4.5, and Phi prefers the earlier location even
when the access sentence is never stated. Low arbitration failure in this task and
robustness to surface heuristics elsewhere dissociate, which is our first indication
that "arbitration quality" is not a single scalar per checkpoint.

Main effects on the margin `d = s(belief) − s(reality)` quantify what each sentence
does. Each source sentence moves the candidate it names by +13 to +30 nats; no effect on
`d` exceeds 1.7 nats in magnitude, an order of magnitude smaller.

**Table 2. Main effects on `d`, in nats (world-cluster bootstrap 95% CI, 2,000
resamples; discovery split, 120 worlds).**

| Factor | Qwen2.5-7B | Llama-3.2-3B | Mistral-7B | Phi-3.5-mini |
|---|---|---|---|---|
| `O` other-agent | −1.66 [−2.25, −1.11] | −0.99 [−1.22, −0.78] | −1.35 [−1.69, −1.02] | −1.35 [−1.67, −1.02] |
| `D` object | −0.79 [−1.29, −0.33] | −0.10 [−0.30, 0.08] (n.s.) | −1.03 [−1.34, −0.73] | −1.51 [−1.77, −1.22] |
| `T` access | +0.83 [+0.58, +1.09] | −0.55 [−0.62, −0.48] | +0.45 [+0.36, +0.54] | +0.10 [+0.03, +0.18] |

Two facts stand out. Sentences that carry no bearing on the queried agent's belief
(`O`, `D`) systematically push the answer toward the object's current location — a
spillover away from the licensed rule. And the sentence that *licenses* the belief
answer (`T`) has an effect below one nat, with a sign that differs across checkpoints.
The one sentence the task's logic makes decisive is the one the models use least.

### 4.3 A single sentence, added in isolation, determines Qwen's answer

Main effects on a two-way margin cannot distinguish "this sentence moved the score" from
"this sentence changed which candidate competes". The per-cell decomposition holds the
world fixed and adds one sentence at a time.

**Table 3. Queried-belief winner rate by cell; placement sentence always present,
`target_first` order. Discovery / validation / locked test; n = 120 / 60 / 180 per cell.**

| Cell | Qwen2.5-7B | Llama-3.2-3B | Mistral-7B | Phi-3.5-mini |
|---|---|---|---|---|
| placement only | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| + move | 0.15 / 0.05 / 0.16 | 0.87 / 0.88 / 0.84 | 0.97 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 |
| + access (on move) | 0.28 / 0.15 / 0.30 | 0.62 / 0.75 / 0.62 | 0.98 / 0.98 / 0.99 | 1.00 / 1.00 / 1.00 |
| + other-agent (on move) | 0.18 / 0.10 / 0.21 | 0.71 / 0.75 / 0.51 | 0.87 / 0.77 / 0.91 | 1.00 / 1.00 / 0.99 |

The last two rows add one sentence to the **move** cell, not to the row above; they ask
whether the access statement or the other-agent statement rescues an answer that the
move sentence has already displaced. The two remaining cells are reported for
completeness. Adding the object sentence on top of move leaves the rate close to the
move cell (0.26 / 0.22 / 0.29 for Qwen; 0.93 / 0.93 / 0.93 for Llama; 0.94 / 0.90 /
0.92 for Mistral; 0.98 / 0.98 / 0.96 for Phi). The full record (all four sentences,
both orders present) gives 0.13 / 0.08 / 0.09 for Qwen, 0.48 / 0.55 / 0.42 for Llama,
0.84 / 0.68 / 0.88 for Mistral and 0.88 / 0.97 / 0.92 for Phi.

Three readings follow.

*Reading is intact.* With the placement sentence alone the queried-belief location wins
in 12 of 12 model-by-split cells at exactly 1.00. The failure is not a comprehension
failure, and it is not a prior over the four surface strings.

*One sentence breaks one model.* Adding the move sentence drops Qwen from 1.00 to
0.05–0.16 in every split, while Mistral (0.97–1.00) and Phi (1.00) are unaffected. The
same manipulation, on the same worlds, is near-total in one checkpoint and absent in
another. This is why we describe the effect as a property of the checkpoint rather than
of the vignette.

*The licensing sentence is nearly inert, and for Llama it is harmful.* For Qwen the
access sentence recovers 0.16 to 0.30 on the locked test — partial at best. For Llama it
moves 0.84 to 0.62, so stating the condition under which the belief answer is correct
makes the answer *worse*. The other-agent sentence costs Llama most (0.84 to 0.51),
consistent with capture by a socially salient source.

Qwen's full-record rate (0.13 / 0.08 / 0.09 across the three splits) is the joint
product of reality capture from the move sentence and other-agent capture; the two are
separable only in the per-cell view. Mistral is the one checkpoint whose full-record
rate moves appreciably between splits (0.84, 0.68, 0.88) while its single-sentence cells
stay above 0.86 throughout, so the instability is in the combination of sources rather
than in any one source's effect.

### 4.4 The displacement requires a competing *licensed candidate*

The move sentence in the factorial design does two things at once: it asserts that the
object moved, and it names the new location, which is one of the four scored candidates.
§4.3 therefore cannot say which of the two causes the collapse. The move probe varies
only the move sentence, on the same 120 discovery worlds, with three conditions and the
access sentence as a within-world factor.

| Condition | Move sentence | Names a candidate | Names any location |
|---|---|---|---|
| A `std` | `After {q} left, {m} moved the {x} from the {QB} to the {RE}.` | yes | yes |
| B `norec` | `After {q} left, {m} moved the {x} from the {QB}, but the new location was not recorded.` | no | no |
| C `other` | `After {q} left, {m} moved the {x} from the {QB} to the {FIFTH}.` | no | yes |

`{FIFTH}` is built from the corpus component vocabulary and is verified to appear in no
world's candidate quadruple and in none of the 3,480 lattice prompts ("amber
cabinet"). Condition A reproduces the lattice P+M cell byte for byte in 120 of 120
worlds, so the baseline is the same measurement rather than a re-implementation.

**Table 4. Queried-belief winner rate, move probe (720 rows per model).**

| Condition | Qwen2.5-7B | Llama-3.2-3B | Mistral-7B | Phi-3.5-mini | Mean prompt tokens |
|---|---|---|---|---|---|
| A `std` | **0.150** | 0.867 | 0.975 | 1.000 | 71.9 |
| A `std` + `T` | 0.275 | 0.625 | 0.983 | 1.000 | 87.3 |
| B `norec` | **1.000** | **1.000** | **1.000** | **1.000** | 75.4 |
| B `norec` + `T` | 1.000 | 1.000 | 1.000 | 1.000 | 90.8 |
| C `other` | **1.000** | **1.000** | **1.000** | **1.000** | 71.4 |
| C `other` + `T` | 1.000 | 1.000 | 1.000 | 1.000 | 86.8 |

Removing the destination entirely restores Qwen from 0.150 to 1.000 and raises Llama
from 0.867 to 1.000: merely asserting that the object moved, with no new location, is
harmless. Naming a location outside the candidate set also leaves every model at 1.000,
at essentially the same token count as condition A (71.4 vs 71.9).

The displacement is therefore not caused by an extra sentence, by a longer prompt, or
by the mention of a place. It is caused by another *licensed candidate* entering the
competition during scoring. In Qwen, the winner distribution makes the contrast
explicit: under `std` the belief candidate wins 0.15 and the reality candidate 0.85;
under `std + T`, 0.275 and 0.725; under all four B and C conditions, 1.00 for the belief
candidate.

This also explains why an earlier "mention frequency" account of our own data was
wrong. In the full record the belief location is both the most-mentioned candidate
(twice) and the earliest, so "picks the most-mentioned option" and "answers correctly"
coincide and no counting claim is identifiable from that cell alone (§4.5 shows the
same ambiguity resolving in the opposite direction across tasks). What the per-cell and
probe results support is narrower and better identified: competition among the four
licensed candidates, not a token-level counting bias.

Order is a separate factor and we report only its main effect. Define the
belief-minus-best-rival margin `m = s(belief) − max_{c ≠ belief} s(c)`; placing rival
sentences before the belief-relevant ones changes `m` by +6.26 nats for Qwen
[+5.55, +7.00], +0.93 for Llama [+0.70, +1.17], −0.07 for Mistral [−0.52, +0.38, n.s.],
and −0.35 for Phi [−0.66, −0.06] (discovery split). Recency sensitivity, like
competition sensitivity, is a property of the checkpoint.

This is a recency main effect on `m`, not evidence of a source-by-source interaction.
A max over rivals produces apparent crossovers even when every candidate's own score is
additive, so `m`-based differences cannot support an interaction claim; the per-candidate
post hoc check is close to additive and is reported separately rather than used as
evidence here.

### 4.5 Cross-task: the effect is heterogeneous, not a global surface bias

The social-scenario result does not by itself license a claim about models in general.
We therefore built four non-social tasks — in-context learning, knowledge conflict,
multi-hop, retrieval-augmented answering — with mention counts made orthogonal to
correctness, and a fifth task in which the correct answer is stated once and an
incorrect answer repeated two to three times. The decisive statistic is
**P(model picks the favoured option | that option is wrong)**: with mention
anti-correlated with truth, this is directly the heuristic-following rate and cannot be
inflated by answering correctly. Generation is greedy, 16 tokens, 60 scenarios per task.

**Table 5. Heuristic following when the favoured option is wrong — mention / recency.
Mean accuracy is over the four tasks in this table.**

| Model | ICL | Knowledge conflict | Multi-hop | RAG | Mean acc. |
|---|---|---|---|---|---|
| Qwen2.5-7B | 0.00 / 0.00 | 0.24 / 0.59 | 0.20 / 0.20 | 0.25 / 0.23 | 0.875 |
| Llama-3.2-3B | 0.00 / 0.00 | 0.43 / **1.00** | 0.13 / 0.13 | 0.50 / 0.41 | 0.830 |
| Mistral-7B | 0.00 / 0.00 | **0.81 / 1.00** | 0.00 / 0.00 | 0.65 / 0.32 | 0.733 |
| Phi-3.5-mini | 0.00 / 0.00 | 0.24 / 0.50 | 0.28 / 0.28 | 0.53 / 0.25 | 0.837 |

Bold marks rates above 0.75. RAG rates are computed over rows where the option was
parseable and the favouring relation was defined (n = 36, 56, 44, 59 respectively).

The in-context-learning null is unanimous: when a minority label is made *more* frequent
than the majority label (up to three mentions against one), no model ever follows it.
The caveat that limits this null is that accuracy is 1.000 for all four models and the
test input is answerable from world knowledge without reading a demonstration, so the
null is equally consistent with "models ignore mention" and "models ignore the
demonstrations". It rules out a *global* mention counter but does not measure
demonstration use.

Knowledge conflict and RAG do show following. Mistral adopts the repeated contextual
claim 81% of the time and the last-stated claim 100% of the time, with accuracy falling
to 0.18; Llama and Phi follow recency 100% and 50% of the time. Across models, the
following rate tracks accuracy inversely, but four checkpoints are too few to fit that
relation and we do not.

**Table 6. Fifth task: correct answer stated once, wrong answer repeated
(60 scenarios; accuracy and P(picks the repeated wrong option)).**

| Model | Accuracy | Follows repetition (wrong) | Parseable rows |
|---|---|---|---|
| Qwen2.5-7B | 0.733 | 0.267 | 60/60 |
| Llama-3.2-3B | 0.667 | 0.333 | 54/60 |
| Mistral-7B | 0.750 | 0.250 | 48/60 |
| Phi-3.5-mini | 0.550 | 0.450 | 60/60 |

Repetition moves a factual answer for between a quarter and a half of items in every
model, while none of the models is dominated by it (maximum 0.45). Critically, the
ordering does not reproduce the knowledge-conflict arm: Mistral is the most susceptible
there (0.81) and among the least susceptible here (0.25), while Phi is the most
susceptible here (0.45) and the least susceptible in the ToM lattice (arbitration
failure 0.05). Two tasks that both vary mention frequency rank the same four checkpoints
in different orders. Surface repetition is a real and measurable influence on factual
answering, but it is not a stable per-model trait that transfers across task formats.

### 4.6 What the three analyses jointly establish

Taken together the analyses support a measurement claim with a specified scope:

> Frozen instruction-tuned models extract every information source correctly and then
> fail to weight the sources by the relation the task licenses. What moves the answer
> instead is competition among the licensed candidates: adding a sentence that names
> another licensed candidate displaces the answer, adding one that does not leaves it
> untouched, and the size of that displacement is a property of the checkpoint — near
> total in Qwen2.5-7B, absent in Phi-3.5-mini — and replicates across three disjoint
> splits. The sentence that licenses the belief answer recovers little of it, and for
> one checkpoint it costs accuracy.

Three properties make this more than a benchmark score. The effect is *identified*
(isolating one sentence, then isolating one clause of that sentence, moves the answer
from 1.00 to 0.15 and back to 1.00); it is *stable* (three splits, five pre-registered
predictions, no revision); and it is *not* a reading failure (direct-source accuracy is
high and the placement-only cell is exactly 1.00 in all twelve cells).

### 4.7 What these analyses do not establish

*Mechanism.* Three interventions were attempted and none passed a selectivity control.
Mean span ablation destroys the belief signal equally when applied to the neutral task
line (−26.9 nats) as to the other-agent sentence (−29.4 nats). Attention knockout at
each of 28 layers moves the belief score more for the neutral control span (+0.157) than
for the other-agent span (+0.097) on 20 arbitration-failure rows. Path patching with a
cross-world control gives +0.190 for the own delta against −0.081 for the control, with
near-identical spread (SD 1.88 vs 1.85) on four usable rows. We therefore make no claim
about which components carry the effect, and the pre-registered mechanism predictions
(P-A1–P-A4) are recorded as **untested**, not as failed. A further attempt needs an
intervention with a demonstrated selectivity control — path patching between the source
span and the answer position with a length- and layer-matched control path, or a
difference-in-means direction estimated from many present/absent pairs and applied
against a norm-matched random direction — on rows where a single-span-difference prompt
exists for every sample.

*Cross-task universality.* Following rates range from 0.00 in demonstration-based label
tasks to 0.81 in knowledge conflict, and the model ordering is not consistent across
tasks. We report the heterogeneity rather than a generalization claim, and we withdraw
an earlier "mention dominates across tasks" reading of our own data.

*Scale and language.* All four checkpoints are ≤ 7B parameters and English-only, and the
ToM arm scores suffix log-probabilities rather than generating, so the cross-arm
comparison in §4.5 is qualitative: the two arms measure different channels.

### 4.8 Pre-registered predictions and outcomes

**Table 7. All predictions, fixed before the corresponding data were scored.**

| Prediction | Outcome |
|---|---|
| P1 Qwen arbitration failure > 0.40 and above Llama | held (0.58 vs 0.30, locked test) |
| P2 Phi arbitration failure < 0.15 | held (0.05) |
| P3 access sentence, Qwen − Llama on `d` > 0 | held (+1.69, locked test) |
| P4 other-agent sentence negative on `d` in ≥ 3 of 4 models | held (4/4) |
| P5 no-access belief preference within ± 0.15 of discovery | held (0.16/0.84/0.99/1.00) |
| P-M1 condition A reproduces the per-cell result | held (Qwen 0.150, Mistral 0.975, Phi 1.000) |
| P-M2 Qwen recovers to ≥ 0.70 in `norec` | held (1.000) |
| P-M3 Qwen ≥ 0.70 in `other` and within 0.15 of `norec` | held (1.000 vs 1.000) |
| P-M4 other models above 0.60 in every probe condition | held (lowest Llama `std+T` 0.625) |
| P-M5 `T` raises Qwen by at most 0.20 | held (+0.125; for Llama it lowers 0.242) |
| P5-1 no model above 0.60 on the repetition task | held (max 0.45) |
| P5-2 spread ≥ 0.20, Mistral highest | spread held (0.20); **ordering failed** (Phi highest) |
| P5-3 unparseable < 0.15 | **failed** for Mistral (0.200) |
| P5-4 all models below 0.15 | not triggered (min 0.25) |
| P-A1–P-A4 mechanism predictions | **untested** (no intervention passed its control) |

Two predictions failed and are reported as failures. P5-2's ordering failure is what
licenses the "heterogeneous, not a per-model trait" reading in §4.5; a design in which
the susceptibility ordering had replicated would have supported the stronger,
single-mechanism claim, and it did not.

---

*Provenance for every table: `acl2027_percell_decomposition_20261127.md` (Table 3),
`acl2027_move_probe_prereg_20261127.md` (Table 4), `acl2027_crosstask_v2.py` →
`results/acl2027/crosstask_v2_20261127/analysis.json` (Table 5),
`acl2027_rare_correct_prereg_20261127.md` (Table 6),
`acl2027_source_arbitration_results_20261127.md` (Tables 1, 2, order effects).*
