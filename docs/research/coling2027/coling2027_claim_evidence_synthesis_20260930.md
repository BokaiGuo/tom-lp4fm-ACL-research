# COLING bounded claim/evidence synthesis

Date: 2026-10-01

Decision: `coling_bounded_claim_spine_validated`

## Research spine

Language form changes behavioral typed source arbitration, but robustness is axis-, checkpoint/family-, and candidate-vocabulary-specific: description order transports across the tested Qwen Instruct checkpoints but not to Llama-3.2-3B-Instruct; negation/evidence and reference form are also checkpoint-bound.

Binary belief-versus-reality accuracy conceals typed wrong-source capture in all nine original checkpoint/scoring settings across Qwen and Llama, and the gap survives prospective exact answer-label balance in the named Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct checkpoints. The gap also persists when both the instruction and query target the queried belief: 7.14% [6.26%, 8.05%] for Qwen and 25.94% [23.87%, 28.00%] for Llama. Explicit source conflict adds a small reliable amplification for Qwen, but not for Llama. Under complete two-token sequence scoring, the hidden wrong-source rate is 12.36% [7.64%, 17.22%] for Qwen2.5-7B-Instruct, 24.31% [15.14%, 33.61%] for Llama-3.2-3B-Instruct, and 13.06% [7.92%, 20.14%] for DeepSeek-R1-Distill-Qwen-7B. The DeepSeek checkpoint uses a Qwen-family backbone and is not an independent-architecture test. The gap is also 17.08% [7.22%, 29.31%] for Qwen2.5-3B-Instruct and 2.78% [0.83%, 5.42%] for Mistral-7B-Instruct-v0.3. Mistral supplies an independent-architecture replication of the measurement gap, while its description/reference intervals are unresolved and its negation/evidence effect is negative. Under a second wordpiece-disjoint Mistral vocabulary, the gap is 10.56% [5.00%, 17.22%], with a paired increase of 7.78 points [2.22, 14.58]. Thus the measurement failure replicates across both frozen vocabularies, but its magnitude is vocabulary-sensitive. At a frozen 1.5x odds margin, all seven tested checkpoint/profile controls retain positive world-bootstrap lower bounds, ruling out exact or near ties as a complete explanation of the behavioral measurement gap.

## Claim gates

| Claim | Status | Evidence grade | Critical boundary |
|---|---|---|---|
| Description order changes typed answer-interface topology across the tested Qwen Instruct checkpoints and transports to Llama-3.2-3B-Instruct. | `supported_within_qwen_lineage_cross_family_failed` | moderate_qwen_lineage_with_direct_llama_boundary | Llama-3.2-3B-Instruct is null overall with opposite length-block directions; Qwen2.5-7B Base full-sequence gate also failed, and the complete-sequence description interval includes zero in the tested Mistral checkpoint. |
| Negation/evidential wording has a stable positive topology effect. | `contradicted_checkpoint_sensitive` | contradicted_outside_qwen25_7b_instruct | Qwen2.5-3B is unresolved; Qwen3-0.6B, Llama-3.2-3B, and Mistral-7B are negative in at least one tested interface; Base is null/negative. |
| Reference form is a stable null/control axis. | `not_supported_checkpoint_sensitive` | contradicted_by_qwen3_06b | Qwen3-0.6B has a clearly negative interval; Mistral is unresolved under complete-sequence scoring. |
| Matched Qwen2.5-7B Instruct and Base checkpoints differ on description-order and negation/evidence topology. | `supported_single_and_multitoken` | moderate_within_one_matched_checkpoint_pair | Observational checkpoint comparison; many training differences are bundled. |
| Binary belief-versus-reality accuracy overstates typed source control. | `supported_all_tested_settings` | moderate_high_across_tested_qwen_and_llama_answer_interfaces | Forced-choice candidate interface and a limited Qwen/Llama checkpoint sample; prevalence is not naturalistic. |
| The results identify an internal causal belief-binding mechanism. | `not_supported` | behavioral_interface_only | All current outcomes are answer-interface log-probability contrasts. |
| The frozen construction pairs preserve event state, answer targets, and typed source identities. | `supported_task_invariance_without_exact_description_length_subset` | exact_manifest_audit_720_pairs | No pair is exactly matched in description-token length; lexical diagnostics do not establish manipulation purity. |
| The non-null 40-world topology results survive deletion of any single world. | `supported_all_seven_non_null_cells` | leave_one_world_out_world_bootstrap | Single-world robustness does not establish population generality; the tested worlds remain synthetic and the checkpoint sample is limited. |
| The binary-correct/typed-wrong gap remains positive after a global answer-token prior diagnostic. | `supported_post_hoc_four_instruct_checkpoints` | post_hoc_leave_one_world_out_additive_diagnostic | Token effects are large and token-role assignment is imbalanced; the additive diagnostic is neither an orthogonal design nor a causal correction. |
| The binary-correct/typed-wrong gap survives prospective exact answer-label balance in the named Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct checkpoints. | `supported_two_named_cross_family_checkpoints` | prospective_exact_balance_40_world_two_checkpoint_replication | The evidence covers two named checkpoints and eight single-token labels; it does not establish arbitrary-vocabulary or universal model-family transport. |
| The binary-correct/typed-wrong gap persists when both the instruction and query target the queried belief. | `supported_two_named_cross_family_checkpoints` | prespecified_query_aligned_40_world_two_checkpoint_control | The result is behavioral and limited to two named checkpoints and a controlled forced-choice interface. Explicit source conflict reliably amplifies the gap for Qwen2.5-7B-Instruct but not for Llama-3.2-3B-Instruct. |
| The binary-correct/typed-wrong gap survives complete two-token sequence scoring in Llama-3.2-3B-Instruct. | `supported_named_checkpoint_fixed_two_token_interface` | prespecified_20_world_complete_sequence_gate | The eight candidate phrases are fixed and tokenizer-specific. All three full-sequence topology intervals include zero, so measurement robustness does not imply topology invariance. |
| The binary-correct/typed-wrong gap survives complete two-token sequence scoring in DeepSeek-R1-Distill-Qwen-7B. | `supported_named_checkpoint_fixed_two_token_interface` | prespecified_20_world_named_checkpoint_complete_sequence_gate | This is not an independent-architecture replication because the checkpoint uses a Qwen-family backbone and tokenizer. Description order retains the Qwen direction, but negation/evidential wording reverses it. |
| The binary-correct/typed-wrong gap survives complete two-token sequence scoring in Qwen2.5-3B-Instruct. | `supported_named_checkpoint_fixed_two_token_interface` | prespecified_20_world_within_qwen_scale_complete_sequence_gate | This is a within-Qwen scale/checkpoint replication, not an independent-family test. Description order is positive, while reference and negation/evidence remain unresolved. |
| The binary-correct/typed-wrong gap survives complete two-token sequence scoring in Mistral-7B-Instruct-v0.3. | `supported_named_independent_architecture_fixed_two_token_interface` | prespecified_20_world_independent_architecture_complete_sequence_gate | The effect is small and covers one Mistral checkpoint with tokenizer-specific phrases. Description and reference are unresolved, while negation/evidence is negative, so the linguistic topology does not transport. |
| The Mistral complete-sequence measurement gap survives a second, wordpiece-disjoint two-token candidate vocabulary. | `supported_two_frozen_vocabularies_with_magnitude_sensitivity` | prespecified_paired_20_world_candidate_vocabulary_ablation | The second profile raises the hidden wrong-source rate by 7.78 percentage points [2.22, 14.58] and changes description-order topology from unresolved to positive. Two frozen vocabularies do not establish arbitrary-vocabulary invariance or profile equivalence. |
| Typed wrong-source capture is not explained only by exact or near ties between queried belief and the winning wrong source. | `supported_seven_named_profiles_at_frozen_1_5x_odds_margin` | frozen_threshold_20_world_bootstrap_margin_audit | Rates and retention vary substantially across profiles, from 1.67% to 21.11% robust capture and from 47.8% to 86.9% retention. The audit does not pool checkpoints or identify an internal mechanism. |

## Reader-facing hierarchy

1. Lead with the measurement problem: binary accuracy can label a response correct even when another typed source outranks the queried belief.
2. Lead the robustness case with the prospective exact label-balance result in the named Qwen and Llama checkpoints; keep this distinct from topology transport.
3. Use the query-aligned control to show that the measurement gap is not contingent on an explicit instruction/query source conflict; report conflict amplification as Qwen-specific rather than shared.
4. Use the Qwen, Llama, and Mistral complete-sequence results to establish robustness to a fixed equal-length two-token answer interface, with DeepSeek as an additional named Qwen-backbone checkpoint. The second wordpiece-disjoint Mistral profile shows that the gap survives two frozen vocabularies while its magnitude changes. Do not convert this into arbitrary-vocabulary, population-level model-family, or topology invariance.
5. Present description order as a Qwen-lineage transport result with a direct Llama boundary, not as a cross-family linguistic law.
6. Use negation/evidence and reference form as informative boundaries, not as failed clutter: they show that language sensitivity is axis- and checkpoint-specific.
7. Present the matched Instruct/Base separation as a behavioral checkpoint difference, never as a causal instruction-tuning effect.
8. Describe the stimuli as controlled construction packages: all 720 pairs preserve task semantics, but no exact description-token-length subset exists.
9. Report that all seven non-null 40-world cells survive every single-world omission; keep this separate from model-family generality.
10. Treat leave-one-world-out lexical debiasing as a post-hoc robustness diagnostic: all four adjusted gaps remain positive, but token effects are large and token-role assignment is not balanced.

## Scope boundary

Allowed: tested named Qwen, Llama, DeepSeek, and Mistral checkpoints, two frozen Mistral candidate vocabularies, frozen stimuli, behavioral answer interface.

Forbidden: model-family generality, human psycholinguistic universality, natural-language prevalence, causal instruction-tuning attribution, or internal causal mechanism.

This is an internal research synthesis. No manuscript source was modified.
