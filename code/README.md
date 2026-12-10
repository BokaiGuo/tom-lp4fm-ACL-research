# Research code

This directory contains the shareable experiment and analysis code for the
LP4FM/COLING and ACL 2027 research tracks.

- `scripts/`: experiment builders, scoring and analysis utilities, audits, and
  figure-generation code.
- `tom_experiment/`: reusable experiment modules.
- `tests/`: Python test sources (no model checkpoints or private annotation
  tables).
- `acl2027_package_20261210/`: curated ACL 2027 scripts, protocols, and
  machine-readable design metadata.

The package intentionally excludes model weights, virtual environments,
activation dumps, raw score rows, human annotation tables, and restricted
third-party benchmark records. The source workspace may contain additional
local inputs that are not part of this public code snapshot. Consequently,
this is a source release, not a claim that every experiment can be replayed
from this repository alone. See each research protocol for its data and model
requirements.
