# COLING 2027 construction-purity audit verdict

## Decision

The frozen Stage 58 manifest passes the exact task-invariance gate, but it does
not contain an exact description-token-length-matched subset for any of the
three prespecified contrasts. The supported description is therefore
**controlled construction contrasts/packages under fixed task semantics**.
The audit does not support an isolated linguistic primitive or manipulation
purity claim.

## Audited population

- Manifest: `results/coling2027/stage58_independent_topology_20260930/manifest/stage44_linguistic_pressure_stimuli.jsonl`
- Manifest SHA-256: `7ce442b05ecdc2a169932943d2ffb94ec61c3e3975329f66e82c15db7ce1c8ea`
- Manifest rows: 2,640
- Parent stimuli: 240 (40 crossed worlds x 3 pressure topologies x 2 target context lengths)
- Frozen two-arm comparisons: 720, with 240 pairs per axis
- Rows entering the frozen comparisons: 1,440
- Third arms (`pronoun_resolved` and `source_explicit`) remain outside these
  frozen two-arm comparisons.

## Exact task invariance

All 720 pairs preserve:

- the crossed world and latent signature;
- the complete event manifest and target story block;
- queried, comparison, and decoy agent identities;
- target and distractor object identities;
- belief, reality, other-agent, and object-distractor answers;
- the candidate-answer map and queried-belief correctness key;
- the query-specified source and instruction-promoted comparison source;
- pressure topology, target context length, and single-token answer status;
- the full prompt remainder after removing the declared description and neutral
  padding fields.

There are zero failures. Both arms of every pair hit the same full-prompt token
length, so the absolute full-prompt token difference is zero throughout.

## Descriptive lexical diagnostics

| Construction contrast | Pairs | Description-token difference | Character edit distance | Word Jaccard | Multiset overlap | Exact description-length pairs |
|---|---:|---:|---:|---:|---:|---:|
| Description order | 240 | 3 throughout | 134 throughout | 0.300 | 0.273 | 0 |
| Reference form | 240 | 5--6 (median 6; mean 5.95) | 88--97 (median 93; mean 92.6) | 0.429 | 0.400 | 0 |
| Negation/evidential wording | 240 | 1 throughout | 106 throughout | 0.407 | 0.351 | 0 |

These are descriptive distances, not post-hoc acceptance criteria. In
particular, equal final prompt length is achieved by neutral-padding
compensation and does not make the construction descriptions lexically
identical or equal in description-token length.

## Claim boundary

Allowed:

- exact preservation of task semantics, event state, answer targets, and source
  identities across the frozen construction pairs;
- descriptive reporting of token-length, edit-distance, and overlap diagnostics;
- behavioral answer-interface arbitration under controlled construction
  packages.

Not allowed:

- an exact description-token-length-matched subset (the subset is empty);
- manipulation purity or an isolated psycholinguistic primitive;
- internal causal source selection, human theory of mind, or universal model
  family behavior.

## Correction to the preliminary audit

The preliminary result directory had been produced from an older 1,980-row,
30-world manifest and reported 540 pairs. The corrected audit is bound to the
Stage 58 2,640-row, 40-world manifest and explicitly rejects missing or
duplicate arms. Only the corrected 720-pair result is admissible for the COLING
evidence record.

