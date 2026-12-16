# COLING internal numeric trace registry

Every grouped number below resolves to one frozen source row or JSON field and the script that produced it. This registry is internal: it does not edit or compile the paper.

| ID | Claim slot | Exact source selector | Producer |
|---|---|---|---|
| T01 | independent_qwen_topology_description_order | `results/coling2027/stage58_independent_topology_20260930/audit/stage58_independent_topology_matrix.csv :: linguistic_axis=description_order` | `scripts/build_stage58_independent_topology_audit.py` |
| T02 | independent_qwen_topology_coreference_pronoun_ambiguity | `results/coling2027/stage58_independent_topology_20260930/audit/stage58_independent_topology_matrix.csv :: linguistic_axis=coreference_pronoun_ambiguity` | `scripts/build_stage58_independent_topology_audit.py` |
| T03 | independent_qwen_topology_negation_evidential_wording | `results/coling2027/stage58_independent_topology_20260930/audit/stage58_independent_topology_matrix.csv :: linguistic_axis=negation_evidential_wording` | `scripts/build_stage58_independent_topology_audit.py` |
| T04 | exact_label_balance_Qwen2.5-7B-Instruct | `results/coling2027/stage68_balanced_source_identifiability_20261001/balanced_accuracy_source_summary.csv :: model=Qwen2.5-7B-Instruct` | `scripts/build_stage68_balanced_source_identifiability.py` |
| T05 | exact_label_balance_Llama-3.2-3B-Instruct | `results/coling2027/stage68_balanced_source_identifiability_20261001/balanced_accuracy_source_summary.csv :: model=Llama-3.2-3B-Instruct` | `scripts/build_stage68_balanced_source_identifiability.py` |
| T06 | query_aligned_control_Qwen2.5-7B-Instruct | `results/coling2027/stage69_query_aligned_control_20261001/audit_qwen_frozen_manifest/query_aligned_source_summary.csv :: model=Qwen2.5-7B-Instruct` | `scripts/build_stage69_query_aligned_control_audit.py` |
| T07 | query_aligned_control_Llama-3.2-3B-Instruct | `results/coling2027/stage69_query_aligned_control_20261001/audit_qwen_frozen_manifest/query_aligned_source_summary.csv :: model=Llama-3.2-3B-Instruct` | `scripts/build_stage69_query_aligned_control_audit.py` |
| T08 | qwen_complete_two_token_measurement_gap | `results/coling2027/accuracy_source_identifiability_20260930/accuracy_source_summary.csv :: dataset=multitoken_independent_instruct` | `scripts/build_coling_accuracy_source_identifiability.py` |
| T09 | llama_complete_two_token_measurement_gap | `results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_source_summary.csv :: single summary row` | `scripts/build_stage70_llama_multitoken_audit.py` |
| T10 | llama_single_to_full_interface_shift | `results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_source_summary.csv :: single summary row` | `scripts/build_stage70_llama_multitoken_audit.py` |
| T11 | llama_full_sequence_topology_boundary | `results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_topology_diagnostic.csv :: all three linguistic_axis rows` | `scripts/build_stage70_llama_multitoken_audit.py` |
| T12 | strict_construction_invariance | `results/coling2027/strict_stimulus_audit_20260930/strict_stimulus_decision.json :: top-level JSON fields` | `scripts/audit_coling_strict_stimulus_pairs.py` |
| T13 | small_n_outlier_stability | `results/coling2027/small_n_outlier_sensitivity_20260930/small_n_sensitivity_decision.json :: top-level JSON fields` | `scripts/build_coling_small_n_sensitivity.py` |
| T14 | deepseek_complete_two_token_measurement_gap | `results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_source_summary.csv :: single summary row` | `scripts/build_stage71_deepseek_multitoken_audit.py` |
| T15 | deepseek_full_sequence_topology_boundary | `results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_topology_diagnostic.csv :: all three linguistic_axis rows` | `scripts/build_stage71_deepseek_multitoken_audit.py` |
| T16 | matched_instruct_base_single_token_topology_difference | `results/coling2027/stage60_qwen25_base_independent_topology_20260930/audit/stage60_paired_checkpoint_contrast.csv :: all three linguistic_axis rows` | `scripts/build_stage60_independent_checkpoint_replication.py` |
| T17 | matched_instruct_base_complete_sequence_topology_difference | `results/coling2027/stage61_qwen25_base_multitoken_20260930/audit/stage61_multitoken_paired_checkpoint_contrast.csv :: all three linguistic_axis rows` | `scripts/build_stage61_multitoken_checkpoint_audit.py` |
| T18 | qwen_complete_sequence_topology | `results/coling2027/multitoken_robustness_20260930/audit/multitoken_topology_matrix.csv :: all three linguistic_axis rows` | `scripts/build_coling_multitoken_audit.py` |
| T19 | qwen25_3b_complete_two_token_measurement_gap | `results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_source_summary.csv :: single summary row` | `scripts/build_stage72_mistral_multitoken_audit.py` |
| T20 | qwen25_3b_complete_sequence_topology | `results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_topology_diagnostic.csv :: all three linguistic_axis rows` | `scripts/build_stage72_mistral_multitoken_audit.py` |
| T21 | mistral_complete_two_token_measurement_gap | `results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_source_summary.csv :: single summary row` | `scripts/build_stage72_mistral_multitoken_audit.py` |
| T22 | mistral_complete_sequence_topology_boundary | `results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_topology_diagnostic.csv :: all three linguistic_axis rows` | `scripts/build_stage72_mistral_multitoken_audit.py` |
| T23 | mistral_second_lexical_profile_measurement_gap | `results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_source_summary.csv :: single summary row` | `scripts/build_stage72_mistral_multitoken_audit.py` |
| T24 | mistral_second_lexical_profile_topology_boundary | `results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_topology_diagnostic.csv :: all three linguistic_axis rows` | `scripts/build_stage72_mistral_multitoken_audit.py` |
| T25 | mistral_paired_lexical_profile_sensitivity | `results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_lexical_profile_comparison.csv :: single paired-profile summary row` | `scripts/build_stage74_mistral_lexical_profile_comparison.py` |
| T26 | wrong_source_positive_margin_robustness | `results/coling2027/stage75_wrong_source_margin_20261001/primary_margin_status.csv :: all seven checkpoint/profile rows at odds_ratio=1.5` | `scripts/build_stage75_wrong_source_margin_audit.py` |

## Use boundary

Future manuscript integration should copy values only from this registry or its hashed upstream files, then preserve each row's allowed interpretation and forbidden extension. No LaTeX source or submission artifact was touched in generating it.
