# ToM–LP4FM Research Program

Research collaboration repository for the submitted LP4FM study and its long-term research program on language, representation, source arbitration, rule updating, and behavioral control.

## Current Position

- **Submitted foundation**: LP4FM studies typed source arbitration under linguistic pressure.
- **Current flagship**: licensed-candidate competition and relation-conditioned source weighting.
- **Design status**: inference-only mainline frozen locally; external timestamp still pending.
- **Evidence status**: substantial exploratory evidence, including passed and failed gates; not yet claim-eligible.
- **Program hypothesis**: reasoning depends not only on what a representation entails, but on what it constructs as recoverable, identifiable, accessible, and behaviorally controlling.

## Start Here

1. [Long-term research program](MASTER_RESEARCH_PLAN.md)
2. [Frozen next-study design](research/frozen_oral_research_design_20260912_zh.md)
3. [Exact-neighbor literature map](research/literature_evidence_map_new_study_20260912_zh.md)
4. [Document governance index](docs/program/DOCUMENT_GOVERNANCE_zh.md)
5. [Machine-readable roadmap](docs/program/long_term_research_roadmap.json)
6. [LP4FM evidence report](evidence/PROJECT_REPORT_zh.md)
7. [Evidence ledger](evidence/EVIDENCE_LEDGER.md)
8. [ACL 2027 progress update (2026-11-22)](research/acl2027_progress_update_20261122.md)
9. [ACL 2027 progress update (2026-12-11)](research/acl2027_progress_update_20261211.md)
10. [Current evidence state](research/acl2027_evidence_state_20261209.md)
11. [Compact machine-readable evidence](evidence/acl2027_20261211/README.md)
12. [Research code snapshot](code/README.md)
13. [COLING 2027 manuscript](manuscript/coling2027/main.pdf)
14. [COLING 2027 evidence snapshot](evidence/coling2027/README.md)

## Repository Structure

```text
.
├── MASTER_RESEARCH_PLAN.md        # Canonical 4–5 year program
├── manuscript/lp4fm2026/          # Submitted manuscript, PDF and Chinese reading version
├── manuscript/coling2027/         # COLING manuscript source and rendered PDF
├── code/                          # Shareable experiment and analysis source
├── evidence/                      # Verified, partial and negative LP4FM evidence
│   └── coling2027/                # COLING aggregate reports and figures
├── research/                      # Current study designs and exact-neighbor audits
├── proposals/                     # Candidate oral branches; not evidence
├── theory/                        # Theory notes tied to the submitted LP4FM line
└── docs/
    ├── program/                   # Governance and machine-readable roadmap
    ├── foundations/               # Type, witness, harmony and focusing plans
    ├── context-representation/    # Long-context and task-description branch
    └── archive/
        ├── chat-exports/          # Historical idea provenance
        ├── synthesis-notes/       # Supplied integrative advice; not evidence
        └── legacy-plans/          # Superseded roadmaps
```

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

1. Put new ideas in `proposals/` and mark them `not_evaluated`.
2. Add exact-neighbor and construct comparisons before promoting novelty.
3. Freeze the object, primary estimand, independent unit and stop condition before running confirmation experiments.
4. Update source artifacts and `evidence/PROJECT_REPORT_zh.md` before changing the master plan.
5. Preserve failed gates and negative results.
6. Move superseded plans to `docs/archive/` rather than deleting provenance.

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
