# Training-induced branch overlap audit — 2026-11-22

## Scope

This audit compares the proposed `oral_branch_latent_source_taxonomies` idea
with the training-related material already present in the repository. It is a
design audit, not evidence, and it does not authorize pretraining or weight
updates.

## Existing branches that already cover the training claim

### `oral_branch_training_induced_composition_phase_transition_20260805`

Already contains the central endpoint-to-trajectory thesis: a checkpoint-indexed
composition signature, Base/Instruct boundary, controlled composition exposure,
primitive-only control, held-out compound pairs, change-point models, and
training-stage interpretation. The proposed ADD/MIN/SUPER/NO-COMPOUND injection
cells are therefore not a new paper object; they are a more specific stimulus
factorization of this existing branch.

### `oral_branch_source_accessibility_training_objective_20260805`

Already contains composition calibration, typed routing loss, topology-balanced
routing, off-policy leakage controls, compound-pair and construction-disjoint
splits, and the training-versus-final-readout distinction. A new “source
taxonomy injection” branch must not repackage these as a separate objective
paper.

### `new_source_policy_induction_20260912` and the ACL 2027 master plan

Already provide the no-training alternative: source-policy demonstrations,
consistent/conflicting/shuffled/irrelevant banks, policy swaps, binary-to-
ternary held-out composition, exact-winner execution, and partner-policy
adaptation. This is the correct executable branch under the current
fixed-checkpoint constraint.

### Existing Stage-52 and N0 audits

Stage-52 already tests primitive/compound residuals. The 2026-11-22 N0 audit
found no stable positive residual across score, probability, and rank scales in
the existing post-hoc file. A new training proposal must not silently use the
same residual as a confirmed target.

## What is genuinely new in the reviewed proposal

Only three pieces are incremental rather than duplicated:

1. a latent-source relation prior expressed through matched in-context banks;
2. an explicit dose-response quantity, the shot count needed to override the
   fixed-checkpoint prior (`k*`), with token-budget and position controls;
3. a possible bridge from context-induced relation regrouping to future
   activation/intervention tests, conditional on a fresh N0 confirmation.

These should be folded into the existing policy-identification experiment, not
registered as a fourth training-induced paper.

## Decision and routing

**Do not create a new continued-pretraining branch in this repository.** The
training-level ADD/MIN/SUPER/NO-COMPOUND experiment is already covered by the
2026-08 training-induced branch and conflicts with the project's explicit
no-pretraining scope.

The admissible merge is the inference-only contract:

- consistent / conflicting / relation-shuffled / irrelevant banks;
- 0/1/2/4 demonstrations and early/middle/late positions;
- fluent-prose versus typed-table representation;
- exact winner `W`, vulnerability `V`, hidden failure `H`, and `k*`;
- held-out world/template/lexicon and candidate-string identity controls.

The corresponding executable design is:

`docs/research/acl2027_latent_taxonomy_inference_transfer_20261122.md`

and its machine-readable contract is:

`acl2027_workspace/latent_taxonomy_inference_transfer_contract_20261122.json`.

## Claim boundary

The merged branch can establish a checkpoint-conditional contextual
reorganization effect and prospective exact-winner transfer. It cannot establish
that training data created a latent taxonomy, that Base/Instruct differences
are causal, or that a neuron gate grew during training. Those require a
separate authorized training project and should remain out of the ACL 2027
mainline.
