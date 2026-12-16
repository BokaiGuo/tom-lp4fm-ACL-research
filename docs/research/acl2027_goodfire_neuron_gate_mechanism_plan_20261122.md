# ACL 2027 mechanism extension: source-gate neurons without pretraining

**Status:** protocol addendum, 2026-11-22. All results from this addendum are
exploratory until the checkpoint, corpus, split, and analysis manifest is
externally timestamped before model inspection. The project remains
inference-only: no pretraining, continued pretraining, fine-tuning, adapter
training, or weight editing is permitted.

## Motivation and claim boundary

The supplied Goodfire review is used as a set of falsifiable working
hypotheses, not as evidence that neurons are intrinsically clean or that a
named neuron is a mechanism. The existing study already measures typed source
competition at the answer interface. This extension asks whether a compact,
held-out-predictive intermediate representation can explain that competition
and whether its composition is visible before the final readout.

The strongest admissible claim is a bounded inference-time result for a named
immutable checkpoint, task family, and intervention. A successful result does
not establish a human-like source module, a universal neuron basis, or how the
representation arose during pretraining.

## Experiments

### E1. Source-gate discovery (exploratory → promotion test)

Use the frozen controlled corpus and the existing joint scoring interface. At
the final query position and event-sentence-end position, record residual and
post-gating MLP intermediate activations for all layers. Define the binding
margin as the queried-belief score minus the strongest competing candidate.
For each unit, compute discovery-only association with the margin and with
activation-by-gradient attribution when gradients are enabled in a separate
read-only pass. Rank units only inside the discovery split. A unit can be
promoted to a candidate gate only if its sign and magnitude predict the margin
on a world-disjoint validation split better than (i) a constant, (ii) the
layer mean, and (iii) a ridge model on the full layer activation.

The locked test is used once, after promotion, to report held-out prediction
and is never used for unit selection. The first engineering run may capture
activations without gradients, but is claim-ineligible.

### E2. Layerwise non-additivity profile

For primitive language interventions `A` and `B`, compute the gate activation
residual `S_g = g(A) + g(B) - g(AB) - g(0)` at each layer and candidate unit.
Bootstrap by world, not by prompt row. Report the earliest layer whose
world-bootstrap interval excludes zero and compare it with the final-logit
residual. If non-additivity appears only after unembedding/log-softmax, treat
it as a measurement-scale effect; if it appears in a held-out intermediate
gate and survives matched controls, it supports (but does not prove) an
intermediate compositional bottleneck.

### E3. Clamp intervention (primary mechanism test)

Clamp a promoted gate unit or top-k unit set to its primitive-A value while
adding primitive-B. A shared-bottleneck hypothesis predicts that B's marginal
effect is attenuated after the clamp; independent paths predict preservation of
B's effect. Use three pre-registered controls: a random same-layer unit set,
an activation-matched non-gate set, and a B-selective set. Use a fixed
intervention mask and no parameter updates. The comparison is made on both
the intermediate activation and the full candidate margin, with candidate
tokenization held fixed. This is the scale-independent part of the mechanism
test; it cannot rescue a failed natural benchmark gate.

### E4. Fixed-checkpoint growth comparison

Compare the promoted-unit behavior in Qwen2.5-7B Base/Instruct and Qwen3-8B
without training either model. Possible outcomes are: a shared downstream
reader with changed polarity, a construction-specific unit, or no stable unit
at all. Agreement is defined by held-out predictive value and intervention
effect, not by cosine similarity of arbitrary neuron labels. A failure is a
bounded negative result about transfer, not evidence against the behavioral
audit.

### E5. Sparse sufficiency and external prediction

Retain top-k promoted units, replace the remainder by their world-matched
mean, and test whether the binding margin and hidden-wrong-winner indicator
remain predictable. Evaluate the frozen predictor on FANToM, OpenToM, ToMi,
BigToM, and other already annotated benchmarks only when the candidate mapping
is independently valid. The primary external outcome remains free-generation
error prediction; neuron sparsity is a secondary mechanism diagnostic.

## Frozen analysis and controls

- Discovery/validation/locked-test worlds are disjoint; all ranking and
  threshold choices happen before locked-test access.
- Report both answer-position and event-end hooks, positive/negative poles,
  layer identity, unit count, and exact checkpoint/tokenizer hashes.
- Use world-cluster bootstrap and checkpoint-by-factor interactions. Do not
  pool models into a universal rule.
- Compare raw additive, affine/monotone-link additive, and shrinkage baselines
  before naming a residual subadditive.
- Every intervention has a no-op, random-unit, activation-matched, and
  candidate-order control. Candidate order is randomized in any generation
  evaluation.
- Automated neuron descriptions are hypotheses only; promotion requires
  held-out activation prediction plus intervention evidence.

## Decision routing

No clean gate: report a counterexample to a clean-neuron explanation while
retaining the behavioral audit. Non-additivity only at readout: shrink the
claim to a scale-dependent score effect. Clamp leaves the B effect intact:
report partially overlapping paths rather than a shared bottleneck. No
cross-checkpoint transfer: keep the result checkpoint-conditional. External
prediction failure: do not describe the mechanism as a practical predictor.

## Execution order

1. Freeze and timestamp the E1/E2 input, model, and layer-selection manifest.
2. Run a real GPU engineering smoke on a small discovery subset and verify
   activation shapes, finite values, and immutable-parameter fingerprints.
3. Run E1 discovery, then validation promotion, then E2 layer profile.
4. Only if E1/E2 pass their pre-registered checks, execute E3 clamps and E4
   fixed-checkpoint comparison.
5. Execute E5 external prediction last, with no retroactive model or feature
   changes.

All smoke outputs must be labelled `real_data_exploratory_smoke`,
`claim_eligible=false`, and must not update a scientific gate verdict.
