# Synthetic rewrite factorial pre-analysis design audit log

Date: 2026-10-08

This log records design corrections made before any candidate-set result was analyzed. It is not a record of result-contingent hypothesis changes. No discarded score table was passed to the analysis script, summarized, or used to select a direction.

## Frozen scientific decisions that did not change

- Independent unit: world.
- 144 worlds and 48 rows/world.
- Three provenance conditions, two order conditions, two reference conditions, and four display rotations.
- Primary language directions: event-first minus belief-first vulnerability is positive; controlled-pronoun minus explicit-name vulnerability is negative.
- Provenance remains descriptive after the prior Qwen-positive prediction failed.
- Two language tests are one Holm family; bootstrap resampling keeps all 48 rows of a world together.

## Corrections before the final scoring run

1. **Reference-count balance.** The first draft replaced names by fixed sentence indices. This yielded two replacements in belief-first but one in event-first. The draft manifest (`ed5be8e4...`) and its unanalysed Qwen/partial-Llama score files were archived under `invalid_pre_design_audit_20261008/`. The correction preserves the first target mention as antecedent and replaces every later target mention.
2. **Manipulation fidelity.** A second draft exchanged the absence and update sentences but still began both conditions with the belief statement. It could not honestly operationalize event-first. Manifest `104bf059...` and a 96-row unanalysed Qwen checkpoint were archived under `invalid_pre_manipulation_audit_20261008/`. Event-first now places the real update block before the belief block.
3. **Temporal coherence.** Explicit clock times replaced discourse-dependent “later/afterward” wording, so reverse presentation order remains interpretable without changing the proposition inventory. Unscored manifest `ec215eb5...` was archived under `invalid_pre_temporal_coherence_audit_20261008/`.
4. **Pronoun grammar.** Object-position replacements such as “reached they” were eliminated by rewriting ignorance statements with the target as grammatical subject. Unscored manifest `90dcaa24...` was archived under `invalid_pre_grammar_audit_20261008/`.
5. **Antecedent control.** The focal other-agent sentence originally intervened before the final target pronoun. The final design keeps the belief block contiguous and places focal/neutral sentences after both target pronouns. Unscored manifest `21daf715...` was archived under `invalid_pre_coreference_audit_20261008/`.
6. **Uniform execution batch.** A partial final-manifest Qwen file mixed the first 288 rows scored at batch 8 with later rows scored at batch 16. It was archived under `invalid_mixed_batch_partial_20261008/` without analysis, and the final table was restarted from row zero at batch 16 so every row shares one execution recipe.

## Final lock

The final manifest SHA-256 is `bdb6676b080e1bf70f8d1db391349f7b4a958cbfd3fee64737b123d626f3d584`.

These corrections increase construct validity and test severity by removing reference-count, manipulation-label, temporal-coherence, grammatical, and antecedent confounds. They do not change the estimands, expected directions, sample size, models, evidence tiers, or decision thresholds.
