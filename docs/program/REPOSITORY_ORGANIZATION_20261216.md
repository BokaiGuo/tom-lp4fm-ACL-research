# Repository organization record

**Date:** 2026-12-16
**Scope:** public GitHub tree; no experiment claim changes

## Canonical locations

| Asset | Canonical location |
|---|---|
| ACL benchmark scripts | `scripts/` |
| Probe registry and schema | `bench/` |
| Probe/run inputs | `runs/` |
| Derived outputs | `results/` |
| Research protocols and records | `docs/research/` |
| Candidate branches | `docs/proposals/` |
| Theory notes | `docs/theory/` |
| Release archives | `packages/` |
| Runtime contracts and fixtures | `acl2027_workspace/` |
| Earlier LP4FM/COLING source | `code/` |

## Consolidation performed

- Merged the former top-level `research/` tree into `docs/research/`.
- Preserved seven colliding pre-consolidation variants under
  `docs/archive/research-variants/pre-benchmark-overlay/`.
- Removed the duplicate `code/acl2027_workspace/` mirror; the canonical copy
  remains at repository root.
- Replaced 308 duplicated COLING evidence files with
  `evidence/coling2027/README.md`, which indexes the canonical
  `results/coling2027/` tree.
- Moved the dated 2026-12-10 source snapshot to
  `packages/legacy/acl2027_package_20261210/`.
- Added directory-level entry documentation and ignored generated Python and
  LaTeX build products.

No unique experiment artifact was deleted by the consolidation. Every removed
evidence/workspace file was byte-identical to its retained canonical copy.
Git history remains available for recovery.

## Validation boundary

The public benchmark check is:

```bash
python scripts/acl2027_bench.py check
```

The historical test suite under `code/tests/` is not a public-repository CI
suite. It includes tests that require model snapshots and inputs intentionally
excluded from Git.
