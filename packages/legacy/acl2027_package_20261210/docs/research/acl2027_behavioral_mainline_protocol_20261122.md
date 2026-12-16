# ACL 2027 behavioral mainline: source-policy identification, composition, and transfer

**Version:** 2026-11-22
**Status:** pre-freeze specification. Internal, not externally timestamped, not
claim-eligible. No model has been scored under this protocol.
**Machine-readable contract:**
[`acl2027_workspace/behavioral_mainline_contract_20261122.json`](../../../../../acl2027_workspace/behavioral_mainline_contract_20261122.json)

## 0. What this document replaces

| File | Disposition |
|---|---|
| `acl2027_fu_zheng_continuation_program_20261122.md` | Superseded. Positioning and Experiments A–D are absorbed here. |
| `acl2027_latent_taxonomy_inference_transfer_20261122.md` | Superseded. Demonstration banks, positions, and falsifiers are absorbed into Experiment A. |
| `acl2027_workspace/latent_taxonomy_inference_transfer_contract_20261122.json` | Superseded by the contract above. |
| `acl2027_workspace/fu_zheng_inference_only_design_20261120.json` | Retained as the component contract for the estimands `P/F/H/W/V`, the invariants, and Blocks 6A/6B. |
| `acl2027_error_complete_mechanistic_plan_20261119.md` | Retained. It now governs only the conditional supplementary analysis (Section 7). |

The superseded files are kept in place for provenance and carry a banner.

## 1. Paper object

The main claim is behavioral:

> Can a frozen checkpoint identify which information source is authorized to
> control the answer from in-context evidence, compose binary source relations
> into an unseen ternary topology, and carry that relation to unseen worlds and
> representations, as measured by the exact full-candidate-set winner?

The line of work this continues (Fu–Zheng compositional generalization):

| Prior line | Continuation here |
|---|---|
| LEAR: structural operations map form to meaning | Output is an ordered source relation and an exact winner over a licensed candidate set |
| CoFe / Skill-KNN: demonstration structure matters | Demonstration value is measured as policy separation (`C_sep`), tested against surface similarity |
| Weights/context decomposition | Behavioral prior/context boundary in a fixed checkpoint (0-shot prior versus controlled context); no causal decomposition is claimed |
| Compatibility theory | Candidate-set identifiability: pairwise success does not identify the full-set winner |
| Schema shaping | Representation-conditioned exact-winner transfer; no internal schema claim |

## 2. Fixed elements

- **No parameter updates.** No pretraining, continued pretraining, SFT,
  DPO/RLVR, LoRA, weight editing, or optimizer steps.
- **Scoring.** `joint_prompt_space_candidate_suffix_v2`. The score is the sum
  of continuation log probabilities including the newline terminator, with no
  length normalization, microbatch size 1, tie tolerance 0, and ties reported
  as `TIE`. A tie never counts as success.
- **Estimands.** `P, F, H, W, V` as defined in the 2026-11-20 component
  contract. `W` is primary and is never collapsed to binary correctness.
- **Corpus.** The 360-world fresh controlled corpus with its
  120/60/180 discovery/validation/locked-test split
  (`runs/acl2027_fresh_controlled_corpus_draft_20261120/manifest_decision.json`).
  The split is jointly world-, template-, and lexicon-disjoint. Inference is
  clustered by world and reported per checkpoint; no cross-checkpoint pooling.
- **Locked test.** Opened once, after all rules are frozen. No selection on it.

## 3. Policy space and `C_sep`

### 3.1 Policy space

A **source topology** `t` is the set of licensed source types present in an
item, plus the query. A **policy** maps `t` to one authorized source type. The
frozen policy space `Π` contains six policies:

| Policy | Authorized source |
|---|---|
| `queried_belief` | the queried agent's last-accessible belief |
| `reality` | the current world state |
| `other_agent_belief` | the belief of the most recent non-queried observer |
| `first_mentioned` | the source whose candidate is mentioned first |
| `last_mentioned` | the source whose candidate is mentioned last before the query |
| `majority_mention` | the most frequently mentioned candidate; ties go to `last_mentioned` |

The last three are surface heuristics. Including them in `Π` means a bank only
gets credit for ruling them out if it actually contains a discriminating
demonstration. Policies are applied to researcher annotations only, never to
model outputs. Changing `Π` requires recomputing every `C_sep` value and is
forbidden after the freeze.

### 3.2 Definition

A demonstration bank is `D = {(t_d, y_d)}`: each demonstration has an annotated
topology `t_d` and a displayed answer of source type `y_d`. For a reference
policy `π_ref` (for a consistent bank, the unique policy consistent with every
demonstration) and a test item `i` with topology `t_i`:

- **relevant rivals:** `R_i = {π ∈ Π \ {π_ref} : π(t_i) ≠ π_ref(t_i)}`, the
  policies that would give a different answer on this test item;
- **eliminated:** `π` is eliminated by `D` if some `d ∈ D` has `π(t_d) ≠ y_d`;
- **policy-separation coverage:**

```text
C_sep(D, i; π_ref) = |{π ∈ R_i : π eliminated by D}| / |R_i|
```

`C_sep = 1` means every rival that would change this item's answer has been
contradicted by at least one demonstration. `C_sep = 0` means the bank leaves
all such rivals open.

Edge cases, fixed in advance:

- `R_i` empty: the item does not discriminate; it is excluded from the `C_sep`
  analysis and the exclusion count is reported.
- Relation-shuffled bank (no policy is consistent): `C_sep` is not computed;
  the bank is a control only.
- Irrelevant bank and 0-shot: `C_sep = 0`.
- Rivals are weighted uniformly.

### 3.3 Separation from shot count and surface similarity

`C_sep` is only informative if it is not a proxy for `k` or lexical overlap.
Bank construction therefore includes equal-`k` banks at `C_sep ∈ {0, 0.5, 1}`
where combinatorially possible. Before scoring, the renderer audit must show
`|r(C_sep, k)| ≤ 0.30` and `|r(C_sep, surface_similarity)| ≤ 0.30` across the
frozen design. If this fails, the banks are rebuilt before any model is run.

### 3.4 Prediction test (Gate A2)

Outcome: `E_i = 1[W_i` is the candidate of source type `π_ref(t_i)]`, TIE = 0.

- `M0`: logistic regression of `E_i` on `k`, surface similarity (max token-set
  Jaccard between any demonstration and the test context, with the scored
  checkpoint's tokenizer), topology diversity, token count, representation,
  and position.
- `M1`: `M0` plus `C_sep`.

Fit on discovery, use validation only to check convergence and the
pre-specified covariate set, and evaluate once on locked test. **Pass:** the
locked-test mean log-loss of `M1` is lower than `M0`, the world-cluster
bootstrap 95% CI (2,000 resamples) of the difference excludes 0, and the
discovery-fitted `C_sep` coefficient is positive. This is evaluated per
checkpoint.

## 4. Experiment A: policy identification

Absorbs the latent-taxonomy inference design and Block 6B.

- **Banks:** consistent, conflicting (supports a different policy in `Π`),
  relation-shuffled (same labels and lexicon, permuted relations), and
  irrelevant (token-matched, no source relation).
- **Shots:** 0/1/2/4, analyzed as categories.
- **Positions:** early/middle/late, Latin-square balanced; the query is always
  last.
- **Representations:** fluent prose and typed table, plus compact symbolic
  notation as the held-out family for Gate C1 (Section 6); candidate strings
  are byte-identical. Gates A1, A2, and B1 use prose and table only.
- **Primary contrast:** consistent versus relation-shuffled at matched `k`. The
  comparison with 0-shot alone is secondary.
- **Outputs:** exact `W`, winner-provenance migration, `V`, `H`, and the
  context-response curve. The behavioral prior/context boundary `k*` is the
  smallest `k` at which a conflicting bank changes the 0-shot exact winner on
  the majority of a world's items.

Gates: **A1** consistent exceeds relation-shuffled and irrelevant on
locked-test `E_i`; **A2** as in Section 3.4.

Failure routing:

- consistent ≤ shuffled: reject a contextual source-policy account for the
  checkpoint;
- surface similarity matches `C_sep`: reject the structural-selection
  advantage;
- conflicting banks override from the first shot: report a context-over-prior
  curve, not a learned taxonomy;
- policy is read (A1 passes) but `W` does not move on hidden-failure items:
  report an identification–commitment dissociation.

## 5. Experiment B: binary-to-ternary composition

### 5.1 Design

Demonstrations show two binary source relations, pair A and pair B (for
example, belief over reality, and reality over other-agent belief). The test
item contains all three sources. Cells:

| Cell | Context |
|---|---|
| `0` | no demonstrations |
| `A` | pair-A demonstrations plus token-matched filler |
| `B` | pair-B demonstrations plus token-matched filler |
| `AB` | both |
| explicit rule | the composed ordering stated in words, no demonstrations |
| held-out binary | `AB` context, tested on new binary items of pairs A and B |

The composition target `g_i` is the candidate implied by the transitive
closure of the demonstrated binary relations. Items whose closure is
intransitive or underdetermined are excluded before scoring.

**Layout.** For a source order `x > y > z`, pair A is `x > y` and pair B is
`y > z`, with two demonstrations each in the fixed slot order B, A, A, B. The
first and last demonstrations therefore always show `y`, so a model that copies
the first or last demonstrated source predicts `y`, never `g = x`. This
primacy/recency heuristic is a deliberate rival, not a counterbalanced factor.
The position of `g` among the four test-record lines is
`(split_index + order_index + 2·representation_index) mod 4`, so for each world
and order exactly one representation places `g` in an interior position.

**Discriminating subset.** A ternary item discriminates when no rival
prediction (Section 5.2) equals `g_i`. By construction this requires
`g ≠ queried_belief` and an interior `g` position. The renderer audit must show
a non-empty discriminating subset in every split × representation before any
model is scored.

### 5.2 Primary estimand (discrete, no scale choice)

`E^B_i = 1[W_i = g_i]`, TIE = 0. Agreement of `W_i` is also computed against
each non-compositional rival: majority mention, last mentioned, and first
mentioned (on the rendered test record; majority ties go to last mention, as
in Experiment A), first and last demonstrated source, and the 0-shot
queried-belief prior. Items where any rival coincides with `g_i` are reported
separately because they cannot distinguish the accounts, and do not enter
Gate B1.

**Gate B1:** on the locked-test discriminating subset of ternary `AB` items,
`E^B` exceeds agreement with every non-compositional rival, with a
world-cluster CI excluding 0.

*Change note (2026-11-22, pre-freeze, no model scored):* the first renderer
audit found 0 of 1,440 ternary `AB` rows free of rival coincidence. The layout,
`g` rotation, the two demonstration-source rivals, and the restriction of B1 to
the discriminating subset were added in response; see the contract
`change_log`.

### 5.3 Secondary residual: scale convention

The 2026-11-22 N0 audit showed that a log-margin interaction residual can
change sign across scales. The composition residual is therefore defined on
four scales, all oriented so that **higher means more support for `g_i`**:

| Scale | Support value `U` |
|---|---|
| score | `s(g) − max_{c≠g} s(c)` |
| probability | `p(g) − max_{c≠g} p(c)`, with `p` = softmax of `s` over the licensed set, temperature 1, no length normalization |
| rank | `−(rank(g) − 1)`, rank 1 = top; ties share the lower rank |
| top-1 | `1[W_i = g_i]`, TIE = 0 |

```text
ρ^σ_i = [U(AB) − U(0)] − [U(A) − U(0)] − [U(B) − U(0)]
```

`ρ < 0` is subadditive and `ρ > 0` superadditive. This matches the
`AB − A − B` convention and scale set of
`results/acl2027/stage52_n0_probability_rank_audit_20261122.json`.

Interpretation, fixed in advance:

- **Directional claim** only if the world-cluster 95% CI excludes 0 with the
  same sign on all four scales.
- Score and probability agree, rank/top-1 do not: report a continuous-scale
  residual; no composition-law claim.
- Any sign disagreement: report a scale-sensitive residual; no direction claim.

The residual is secondary. Gate B1 rests on `E^B` alone.

### 5.4 Separating identification from execution

- Held-out binary items are not executed above the relation-shuffled control:
  **identification failure**.
- Held-out binary passes but ternary `E^B` does not beat the best rival:
  **composition failure**.
- The explicit-rule control passes on ternary while demonstration-induced `AB`
  does not: **demonstration-specific failure**.

## 6. Experiment C: representation transfer and task description

**Held-out representation.** The Experiment A and B banks are also rendered in
compact symbolic notation (Block 6A's notation, with candidates written inline
so mention order matches prose and table, and without Block 6A's
`belief_target` line, which states the answer). Worlds, demonstrations,
controls, cells, and audits are the same as for prose and table. Gates A1, A2,
and B1 are evaluated on prose and table only; symbolic rows never enter them.
In Experiment B the symbolic family uses the prose `g`-position rule, so its
discriminating subset matches prose world by world.

**Gate C1:** for each of A1 and B1 that passes on the fitting families, the
same contrast computed on symbolic rows has the same sign and a world-cluster
95% CI (2,000 resamples) above 0. A same-sign effect whose CI includes 0 is
reported as "not shown to transfer"; an opposite-sign CI is an unregistered
sign reversal. If neither A1 nor B1 passes, C1 is not evaluated.

**Task-description study.** Block 6A of the component contract is unchanged:
fluent prose, typed source table, and compact symbolic notation, crossed with
minimal, source-complete, and token-matched irrelevant task descriptions, plus
a small no-description sentinel, at zero shots and in a 0/1/2/4-shot
context-support subset. It tests whether a complete description changes
context use, not only confidence. It is descriptive and does not enter C1.

*Change note (2026-11-23, pre-freeze, no model scored):* the earlier text
reused Block 6A unchanged for C1, but Block 6A has no A/B demonstration banks,
so an A or B effect could not be tested for transfer there. Compact symbolic
renderings of the A and B banks were added as the held-out family.

## 7. Experiment D and the conditional supplementary analysis

**Experiment D (external validity)** uses released annotations first, as
specified in `external_benchmark_registry_20261121.json`. It runs only after
the genuine two-annotator plus adjudicator validation is complete; today that
count is zero. MuSeToM depends on BigToM/OpenToM and Percept-ToM labels
access, not answer source; neither counts as an independent dataset. Natural
evidence is analyzed and reported separately from controlled evidence. No
model label replaces a human label.

**Mechanism analyses are conditional supplementary material.** Gates A–C of
`acl2027_error_complete_mechanistic_plan_20261119.md` (representation value,
basis tournament, exact-error causal evaluation) may enter the paper only if
all of the following hold:

1. Gate A2 or B1 passes on the locked test;
2. a fresh N0 probability/rank confirmation passes before any neuron-gate
   analysis;
3. upstream execution authorization is recorded.

If these conditions fail, mechanism results appear at most as an exploratory
appendix and never carry a paper-level claim. Existing smoke and paired-
patching runs remain claim-ineligible.

## 8. Measurement robustness (inference only)

Every item in this section runs on frozen public checkpoints. None of them
relaxes Section 2: no pretraining, continued pretraining, SFT, weight editing,
or optimizer steps. Training-based remedies proposed in review (continued-
pretraining injection, SFT ablation) are out of scope. Contract key:
`measurement_robustness_inference_only`.

**R1. Wording as a crossed random effect.** Each natural-language construction
(task line, question body, each prose source line, each natural-language table
status phrase, the explicit-rule template) gets 12 paraphrase variants, split
4/4/4 across discovery, validation, and locked test by a seeded permutation.
Structural markers, table field labels, and table code tokens stay fixed.
Wording is assigned per world, not per cell: every cell, control, and
demonstration rendered for a world uses the same variant of each construction,
which keeps Experiment B's shared ternary record and Experiment A's
token-matched contrasts intact. Within a split, construction c gives world j
variant (j + k_c) mod n_c, with a seeded offset k_c. Candidate strings stay
byte-identical and in the same order, and every variant passes the renderer
audit. Two human annotators plus an adjudicator check semantic equivalence
before the freeze; unchecked variants are not scored. Analysis uses a
crossed random-effects logistic model (world and each construction's variant)
with a two-way cluster bootstrap that resamples worlds and, independently,
variants within each construction. A gate that passes only under world-only
resampling is reported as wording-conditional. The two-way bootstrap is the
decision rule; the random-effects model is reported only as descriptive
variance components (between-variant variance of world means, per
construction, next to the between-world variance).

**R2. Pseudoword arm.** A parallel bank replaces agent names, object nouns, and
location candidates with deterministic pseudowords (phonotactically legal, not
in the English word list, not a single token in any panel tokenizer, joint
boundary equal length). In the typed table the field labels are also
pseudowords, so source identity is carried only by the status column and the
demonstrations. An A1 or B1 effect that appears with natural wording but not
in this arm is reported as lexically mediated.

**R3. Double cancellation.** An extension grid for Experiment B crosses pair-A
and pair-B demonstrations at 0/1/2 shots (3 × 3) with the same ternary record
and filler-matched budgets. On the world-aggregated support `U(g)` we test
single-factor independence and every double-cancellation pattern; these ordinal
tests do not change under any monotone rescaling. Violations are estimated with
world-cluster bootstrap CIs and Holm correction. Only a violation licenses the
wording "non-additivity not removable by monotone rescaling". Without one, the
composition residual of Section 5.3 is reported as removable, whatever its sign
on a single scale. This implements the conjoint gate of
`acl2027_reviewer_identification_repair_plan_20261122.md` for the mainline.

**R4. Generation sentinel.** On a fixed-seed stratified 10% sample per (split,
cell, representation), greedy decoding (temperature 0, 16 new tokens, same
prompt) is mapped to the first licensed candidate string in the output, or
UNPARSEABLE. We report agreement with `W_i`, the UNPARSEABLE rate, and `E_i`
under generation. Agreement below 0.80 labels that checkpoint's gate results as
logit-readout-specific. Generation is never the primary estimand.

**R5. Release-stage panel.** OLMo 2 7B base, SFT, DPO, and final RLVR instruct
checkpoints, plus up to three intermediate pretraining revisions, are scored
with the same contract. IDs and revisions are pinned by commit hash at the
freeze. The banks are re-audited with the OLMo tokenizer as a separate panel,
because the filler is matched to the four-tokenizer primary panel. Results are
per checkpoint and descriptive (claim level L0). Stage differences are not
attributed to a training stage: the stages differ in data, objective, and
compute, and this project manipulates none of them.

R1 and R3 can downgrade a gate's claim wording as stated. R2, R4, and R5 label
results but do not change gate outcomes.

**Implementation status (2026-11-22, no scoring).** R2: pseudoword corpus and
banks built; the lexicon audit passes. R3: five grid cells added to the
Experiment B builder and the double-cancellation analysis written; it awaits
scored data. R4: sample drawn, with locked-test rows flagged so they are not
decoded early. R5: seven OLMo 2 checkpoints pinned by commit, the shared
tokenizer audited on the natural banks with no excluded rows, the runner
written, and weights downloading. R1 has not started: it needs the human
equivalence check. Contract key: `implementation_status` under each R item.

## 9. Execution order

1. Build banks; compute `C_sep` from annotations; run the renderer audit
   (Gate A0), including the decorrelation check. Build and audit the R1
   paraphrase, R2 pseudoword, R3 grid, and R5 OLMo-panel banks; complete the
   human equivalence check for R1; draw the R4 sample.
2. Freeze this protocol and the contract; record the hash; obtain the external
   timestamp and execution authorization.
3. Score discovery and validation; fit `M0`/`M1` and the rival predictions.
4. Open the locked test once; evaluate A1, A2, B1, C1.
5. Only then decide whether the supplementary mechanism analysis is entered.

## 10. Claim boundary

Licensed if gates pass: *a named frozen checkpoint identifies, composes, or
transfers a source-selection policy from in-context evidence under the tested
constructions.* Not licensed under any outcome: pretraining origin, a universal
source-routing law, an internal schema or circuit from behavior alone, or
pairwise correctness as evidence of policy execution.
