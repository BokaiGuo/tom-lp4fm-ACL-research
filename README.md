# ToM–LP4FM Research Program

Research assets for LP4FM, COLING 2027, and the ACL 2027 candidate-set/source-arbitration program.

## Current status

- The LP4FM study is the submitted foundation.
- The ACL 2027 benchmark suite is exploratory and remains `claim_eligible: false`.
- Frozen or machine-readable records do not substitute for external timestamping or genuine human annotation.
- Failed gates and negative results are retained as research evidence.

## Start here

| Need | Entry point |
|---|---|
| Current ACL 2027 status | [Evidence state](docs/research/acl2027_evidence_state_20261209.md) |
| Ownership and time experiments | [Forecast results and CPU replay, 2026-12-24](docs/research/acl2027_platform_forecast_20261224_zh.md) |
| Earlier program update | [Progress update, 2026-12-11](docs/research/acl2027_progress_update_20261211.md) |
| Benchmark registry | [bench/README.md](bench/README.md) |
| Compact benchmark release | [packages/README.md](packages/README.md) |
| Experiment code | [scripts/](scripts/) and [code/README.md](code/README.md) |
| One-command option-free ToMi evaluation | [scripts/tomi_option_free_eval/](scripts/tomi_option_free_eval/) |
| Run inputs and manifests | [runs/README.md](runs/README.md) |
| Derived outputs | [results/README.md](results/README.md) |
| Manuscripts | [manuscript/](manuscript/) |
| Evidence boundaries | [evidence/README.md](evidence/README.md) |
| Full document map | [docs/README.md](docs/README.md) |
| Long-term program | [MASTER_RESEARCH_PLAN.md](MASTER_RESEARCH_PLAN.md) |

## Canonical repository layout

```text
.
├── bench/                 # Benchmark schema, registry, and coverage contract
├── scripts/               # Current ACL 2027 benchmark builders/scorers/analyses
├── runs/                  # Immutable probe sets, manifests, and run inputs
├── results/               # Derived model scores, analyses, figures, and audits
├── packages/              # Public release archives and explicitly marked legacy snapshots
├── docs/
│   ├── research/          # Canonical protocols, preregistrations, and result records
│   ├── proposals/         # Not-evaluated candidate branches
│   ├── theory/            # Conceptual and formal notes
│   ├── program/           # Governance and roadmap
│   └── archive/           # Superseded or provenance-only material
├── acl2027_workspace/     # Contracts and controlled engineering fixtures
├── code/                  # Earlier LP4FM/COLING code and reusable modules/tests
├── evidence/              # Reader-facing ledgers and compact evidence summaries
├── manuscript/            # Paper source and rendered manuscripts
└── third_party/           # Licensed upstream benchmark snapshots
```

Canonical locations are intentional. Do not recreate mirrors such as
`research/`, `code/acl2027_workspace/`, or copied COLING result trees under
`evidence/`.

## Evidence Vocabulary

| Status | Meaning |
|---|---|
| `validated` | Protocol-valid evidence supports the bounded claim |
| `partial` | Real evidence with incomplete coverage, controls or transfer |
| `negative` | A tested gate failed; the boundary is retained |
| `submitted` | Included in the current submitted manuscript |
| `not_evaluated` | Design or hypothesis without sufficient empirical evidence |
| `exploratory` | Early analysis that cannot carry a paper claim |
| `conditional` | Starts only after named dependencies pass |
| `historical` / `superseded` | Preserved for provenance but not current guidance |

When documents conflict, use this order:

```text
source artifacts and provenance
> evidence ledgers and project report
> frozen design and exact-neighbor audit
> master plan
> active proposals
> historical plans and chat exports
```

## Research Programs

| Program | Object | Current role |
|---|---|---|
| Relational Control | evidence, governing relation, prior, native action | Current flagship |
| Constructed Representation | types, witnesses, rules, proof search | Formal foundation |
| Structure Recovery | serialization, latent graph, internal recovery | Low-cost pilot |
| Linguistic Experience | language medium and controlled exposure | Conditional expansion |

Mechanistic interpretability, human studies and representation synthesis are validation or capstone layers. They are not parallel active projects.

## Current Execution Rule

The next study starts with one decisive pilot:

```text
same world + same facts + same query + same interface
different demonstration-induced adjudication rule
```

Only a native answer/action change on new content supports rule updating. Rule reporting alone is readout; accepting a changed value is fact updating; same-item replay is not transfer.

## Collaboration Workflow

1. Put new ideas in `docs/proposals/` and mark them `not_evaluated`.
2. Add exact-neighbor and construct comparisons before promoting novelty.
3. Freeze the object, primary estimand, independent unit and stop condition before running confirmation experiments.
4. Update source artifacts and `evidence/PROJECT_REPORT_zh.md` before changing the master plan.
5. Preserve failed gates and negative results.
6. Move superseded plans to `docs/archive/` rather than deleting provenance.
7. Keep generated logs, LaTeX build files, caches, model weights, and virtual
   environments out of Git.

## Important Boundaries

The current repository does **not** establish:

- intrinsic or human-like Theory of Mind;
- a universal belief/source controller;
- a construction-general or checkpoint-invariant composition law;
- broad hidden-state causal mediation;
- causal linguistic relativity from natural-language switching;
- the numerical or mechanistic claims described only in unavailable posters or secondary summaries.

The exact current claim boundary lives in `evidence/PROJECT_REPORT_zh.md` and `evidence/EVIDENCE_LEDGER*`.

## Archived Materials

The chat exports and supplied synthesis notes are intentionally retained for collaborator discussion. They are **idea provenance**, not citable evidence and not executable instructions. Their per-document status is recorded in `docs/program/DOCUMENT_GOVERNANCE_zh.md`.
