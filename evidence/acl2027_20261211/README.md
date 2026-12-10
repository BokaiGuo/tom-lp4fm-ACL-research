# ACL 2027 compact evidence snapshot — 2026-12-11

This directory contains small, machine-readable summaries copied from the
local research workspace. It intentionally excludes model weights, activation
tensors, raw score JSONL files, generated banks, and other large artifacts.

## Contents

- `mainline_a/`: per-checkpoint Gate A summaries.
- `mainline_b/`: per-checkpoint Gate B summaries.
- `lattice/`: four-model source-lattice and split-level analyses.
- `probes/`: move, mask, mask-direction, noun-overlap,
  candidate-destination, and position/role probe analyses.

## Evidence boundary

These files preserve the evidence labels written by the analysis code. They
are exploratory and not claim-eligible unless a file explicitly says
otherwise. Inclusion in Git does not promote a scientific gate.

The mainline locked test has not been scored. The source-lattice pilot has a
separate previously executed locked split; these are different experimental
objects and must not be conflated.

## Provenance

The canonical raw artifacts remain under the local workspace:

```text
/home/gbk/code/ToM/results/acl2027/
/home/gbk/code/ToM/runs/
```

Paths are recorded only for local provenance. They are not expected to exist
in a GitHub checkout.

