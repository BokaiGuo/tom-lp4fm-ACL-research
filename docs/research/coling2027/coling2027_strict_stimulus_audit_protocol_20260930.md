# COLING 2027 strict stimulus audit protocol

This audit evaluates the frozen Stage 58 typed-conflict manifest; it does not
select a cleaner subset or change the three prespecified linguistic contrasts.
The implementation records full pair coverage and rejects missing or duplicate
arms instead of silently overwriting them.

## Scope

- Input: the frozen 2,640-row Stage 58 typed-conflict manifest (40 independent
  crossed worlds).
- Confirmatory axes: description order, reference form, and
  negation/evidential wording.
- Frozen arm pairs: `role_first` vs `state_first`, `name_explicit` vs
  `pronoun_ambiguous`, and `affirmative_direct` vs `negated_exclusion`.
- Pairing unit: parent stimulus, hence 240 pairs per axis and 720 prespecified
  pairs in total. The resolved-pronoun and source-explicit third arms are not
  members of these frozen two-arm contrasts.

## Exact invariance gates

Every pair must preserve the crossed world ID, event manifest, target block,
typed candidate map, queried-belief key, query-target kind, instruction-target
kind, pressure topology, and target context length. All rows must hit their
target length and retain single-token answers. After removing the declared
description and neutral-padding fields, the remaining prompt must be exactly
identical within each pair.

The description must continue to promote the comparison-agent source while the
final query specifies the queried-belief source. This gate prevents the paper's
behavioral margin from being misdescribed as the source licensed by the
instruction.

## Descriptive lexical diagnostics

For each pair, report description and full-prompt token-count differences,
character-level Levenshtein distance, word-level Jaccard overlap, and multiset
token overlap. Also count the exact description-token-length-matched subset.
These quantities diagnose the size of each controlled construction package;
they do not establish manipulation purity and have no post-hoc acceptance
threshold.

## Decision rule

`strict_task_invariance_pass` requires zero exact-invariance failures across all
720 pairs. Lexical diagnostics remain descriptive even when this gate passes.
If the exact description-token-length subset is empty, the audit must say so;
it must not invent a looser post-hoc lexical threshold. No result licenses a
claim that one isolated linguistic primitive caused the observed interaction.
