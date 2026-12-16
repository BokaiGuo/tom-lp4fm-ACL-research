# N0 probability/rank-scale audit — 2026-11-22

## Scope

This is a post-hoc reviewer-attack audit of the existing Stage-52 Qwen score
file. It uses the same crossed items and four candidate answers, averaging the
available context lengths before computing the 2×2 residual

`S = AB - A - B`,

where `A` is passive/unembedded, `B` is local reportative or factive, and
`AB` is the corresponding passive-local compound. It evaluates the residual
on four outcome scales: binding-margin score, four-candidate softmax
probability margin, ordinal queried-belief rank, and binary full-set top-1.

## Exploratory result

The residual is not a stable positive signature across scales in this existing
file. For both reportative and factive constructions, the mean residual is
mostly negative on score and probability scales; rank and top-1 are discrete
and also mostly non-positive. The exact per-item summaries are in the JSON
artifact. This does not establish that the original phenomenon is absent: the
file is post-hoc, was not frozen for N0, and the sign convention/estimand must
be fixed before a fresh confirmation run.

## Decision

**N0 is not passed.** The neuron-level H-gate branch is therefore not promoted
to a mechanism claim. The correct next step is to freeze a fresh 2×2 corpus,
define the score/probability/rank estimands and sign convention in advance,
and run the same test on a world-disjoint confirmation split. If the residual
fails again, the gate-reopening experiment is stopped and the result is
reported as a scale-sensitive or absent interaction. If it survives, only then
may E1 neuron discovery and E3 clamp intervention proceed.

This outcome is itself useful: it prevents selecting neurons to explain a
residual that may be an artifact of the original log-probability scale.

## Artifacts

- Script: `scripts/audit_stage52_n0_probability_rank.py`
- Machine-readable output: `results/acl2027/stage52_n0_probability_rank_audit_20261122.json`
- Input: `runs/stage52_independent_saturation_20260804/stage52_independent_saturation_scores.csv`
