# Mistral second-profile lexical-interface protocol

Date frozen: 2026-10-01, before any score for the second lexical profile was produced.

## Question

Does the complete-sequence binary-correct/typed-wrong measurement gap observed
in Mistral-7B-Instruct-v0.3 survive a second equal-length candidate vocabulary?

The first Mistral profile used eight adjective-plus-`box` phrases and produced a
small positive gap. This experiment is a within-checkpoint lexical-interface
ablation, not another architecture replication.

## Frozen design

- Reuse exactly the same first 20 sorted independent worlds, 120 parent groups,
  three typed-conflict topologies, two context lengths, three linguistic axes,
  and two arms as Stage 72: 720 rows.
- Keep the model, score function, prompt-length targets, source manifest, and
  world-bootstrap unit unchanged.
- Change only the eight location phrases. Every candidate is distinct and
  exactly two Mistral tokens. Unlike the first profile, the second profile uses
  eight different head nouns and has no wordpiece overlap with the first
  profile.
- Frozen mapping: `bin` to `iron bin`, `case` to `hard case`, `closet` to
  `oak closet`, `crate` to `pine crate`, `locker` to `old chest`, `pouch` to
  `paper bag`, `tray` to `food tray`, and `vase` to `clear bowl`.
- Score all candidate phrases by summed autoregressive log probability over
  both answer tokens.

## Primary replication gate

The second-profile replication passes only if all 720 rows pass the frozen
structural audit and the 95% world-bootstrap interval for the second-profile
hidden wrong-source rate has a lower bound above zero. Use 20,000 bootstrap
draws with seed 7401.

## Frozen paired diagnostic

Pair the two lexical profiles by the unchanged 720 stimulus IDs. Compute the
second-minus-first hidden wrong-source rate within each world and bootstrap the
20 world-level differences with 20,000 draws and seed 7402. This difference is
descriptive: a nonzero interval indicates profile sensitivity, whereas an
interval containing zero does not establish equivalence.

Report the three topology interactions for the second profile as descriptive
diagnostics. They are not confirmatory transport gates.

## Claim boundary

Passing supports robustness to two frozen Mistral two-token vocabularies in one
named checkpoint. It does not establish arbitrary-vocabulary invariance,
natural-language prevalence, population-level model-family generality, or an
internal causal mechanism.

This is a research-only protocol. It does not modify the manuscript or any
submission package.
