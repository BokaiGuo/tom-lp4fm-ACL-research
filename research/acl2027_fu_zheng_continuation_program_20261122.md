# Continuing the Fu–Zheng compositional-generalization line

> **Superseded (2026-11-22):** merged into [`acl2027_behavioral_mainline_protocol_20261122.md`](./acl2027_behavioral_mainline_protocol_20261122.md). Retained for provenance only.

**Status:** research-program addendum, 2026-11-22. Fixed-checkpoint,
inference-only, and not externally timestamped.

## Positioning

Our project is not a generic survey of compositional generalization. It extends
the Fu–Zheng line by changing the unit of composition from an answer function
to a typed source-selection relation:

```text
language structure
  -> source-relation composition
  -> context-induced policy identification
  -> exact candidate-set commitment
  -> natural-generation error and action transfer
```

The central question is not merely whether a model produces the right answer.
It is whether the model identifies which information source is authorized to
control the answer, and whether that relation transfers to an unseen world,
representation, or conflict topology.

## Direct continuation of the four lines

### 1. From LEAR to typed source composition

LEAR asks whether reusable structural operations can map compositional form to
meaning. We retain the structural emphasis but define the output as an ordered
source relation and an exact winner over a licensed candidate set. Binary
source conflicts are used for discovery; ternary and held-out source
combinations test genuine relation composition rather than memorized answer
patterns.

### 2. From CoFe and Skill-KNN to diagnostic demonstrations

Demonstration quality is operationalized by source-relation separation, not
surface similarity. For each frozen bank, compute policy-separation coverage
`C_sep(D)` and compare structural retrieval against random, lexical-similarity,
diversity, and token-budget-matched baselines. The prediction is prospective:
`C_sep` must predict exact held-out winner execution better than count and
surface features.

### 3. From weights/context decomposition to fixed-checkpoint prior/context

We do not reproduce training interventions. Instead, compare the immutable
checkpoint prior (`0` demonstrations) with controlled consistent, conflicting,
shuffled, and irrelevant context. The shot threshold `k*` at which context
changes the exact winner is a behavioral boundary, not an estimate of a
weights/context causal decomposition.

### 4. From compatibility theory to candidate-set identifiability

The relevant compatibility object is between a checkpoint's available source
relation and the evaluation's candidate set, representation, and conflict
topology. A pairwise score can be correct while the model chooses a different
licensed source in the full set. We therefore report `P`, `F`, `H`, `W`, and
`V`, with world-clustered uncertainty and held-out lexical/representation
families.

### 5. From schema shaping to representation-conditioned transfer

Natural prose, typed tables, and minimal symbolic forms are semantically
matched input representations. Candidate strings remain byte-identical. A
representation effect is promoted only if it changes held-out exact winner or
context response beyond token-length and surface controls; it is not called a
universal schema or internal mechanism.

## Main research program

### Experiment A — policy identification

Use consistent, conflicting, relation-shuffled, and irrelevant demonstration
banks at 0/1/2/4 shots. Evaluate new worlds, lexicons, and templates. Primary
outcome: exact full-set winner `W`; secondary outcomes: `V`, `H`, and winner
provenance migration.

### Experiment B — source-relation composition

Train no model. Provide binary source-relation demonstrations and test an
unseen ternary topology in the frozen checkpoint. Compare pairwise composition,
majority/recency, source-order, and explicit-rule controls. Separate policy
identification failure from execution failure.

### Experiment C — representation × task description

Cross fluent prose, typed table, and minimal symbolic representation with
complete versus insufficient task descriptions and the same demonstration
banks. Test whether task description selectively changes context use rather
than simply increasing answer confidence.

### Experiment D — natural external validity

Apply only to released, already annotated resources such as FANToM, OpenToM,
ToMi, BigToM, COMMON-ToM, MuSeToM, and Percept-ToM when their access/source
annotations support a valid candidate mapping. Do not invent a third-party
label or treat a benchmark's binary answer as a source-policy annotation.

## Hard gates

1. Renderer and semantic-equivalence audit passes before scoring.
2. `C_sep` predicts held-out exact `W` beyond count and surface baselines.
3. Relation-shuffled and irrelevant controls are included at matched token
   budgets.
4. At least one held-out representation or topology transfers without an
   unregistered interaction reversal.
5. Natural benchmark evidence is analyzed separately from controlled synthetic
   evidence; no human annotation is silently replaced by model labels.

## Failure routing

- Policy reading without native winner change: report identification–commitment
  dissociation.
- Binary success but ternary failure: report limited relation composition.
- Surface-similarity baseline matches structural retrieval: reject the claimed
  skill-selection advantage.
- Representation-specific effect only: report interface-conditional behavior.
- No external transfer: retain a controlled fixed-checkpoint result and do not
  claim general compositional intelligence.

## Explicit exclusions

This continuation does not perform pretraining, continued pretraining, SFT,
DPO/RLVR, weight editing, or checkpoint-origin inference. The existing
training-induced branch remains a separate conditional project and is not
duplicated here.
