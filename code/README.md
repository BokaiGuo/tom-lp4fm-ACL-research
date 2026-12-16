# Research code

This directory contains the earlier LP4FM/COLING experiment code, reusable
modules, and tests.

- `scripts/`: LP4FM/COLING builders, audits, and figure-generation utilities.
- `tom_experiment/`: reusable experiment modules.
- `tests/`: historical source-workspace tests. Some require local model
  snapshots, private/unpublished inputs, or the original full workspace and
  are not the validation entry point for the public repository.

The current ACL 2027 benchmark entry points live at repository-root
[`scripts/`](../scripts/), with protocols in [`docs/research/`](../docs/research/)
and registered probes in [`bench/`](../bench/). The older 2026-12-10 package
snapshot is retained under
[`packages/legacy/acl2027_package_20261210/`](../packages/legacy/acl2027_package_20261210/).

Model weights, virtual environments, private annotations, and restricted
third-party data are intentionally excluded.

For the self-contained public benchmark check, run:

```bash
python scripts/acl2027_bench.py check
```
