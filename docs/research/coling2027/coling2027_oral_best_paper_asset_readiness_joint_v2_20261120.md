# Oral/best-paper research-asset readiness (joint-v2, 2026-11-20)

This audit covers research assets only; it does not modify the manuscript or submission package.

## Gates

- **controlled_candidate_set_diagnostic:** `pass` — experiment_0 validated_complete plus four-model bridge complete
- **synthetic_language_intervention:** `pass` — experiment_1 validated_complete
- **four_model_controlled_bridge:** `partial_model_conditional` — {'path': '/home/gbk/code/ToM/results/coling2027/fresh_bridge_replication_20261009/four_model_generation_bridge_analysis_joint_v2.json', 'cross_model_gate_pass': False, 'four_architecture_complete': True, 'phi_hidden_failures_joint_v2': 5}
- **natural_human_candidate_validation:** `blocked_external_human_observation` — {'FANToM_rows': 237, 'OpenToM_rows': 343, 'human_marked_eligible': 0, 'genuine_human_responses_present': False}
- **natural_benchmark_decision_utility:** `not_met_on_controlled_bridge_and_natural_scores_not_authorized` — {'benchmark_decision_reversal_observed': False, 'pairwise_selected_model': 'Mistral-7B-Instruct-v0.3', 'full_set_selected_model': 'Mistral-7B-Instruct-v0.3', 'natural_model_scoring_authorized': False}
- **cross_dataset_option_free_prediction:** `blocked_by_human_validation_and_scores` — analysis_and_dual_human_mapping_implemented_pending_inputs
- **model_identity_and_reproducibility:** `pass_artifact_identity_lock_cuda_unavailable_at_capture` — {'all_runtime_files_match_modelscope': True, 'lock_path': '/home/gbk/code/ToM/results/coling2027/reproducibility_lock_20261120/research_environment_lock.json', 'lock_sha256': '2533ed6823174e5bd76ed2b2f763f3ea7fcdf54483809e8d1779caf1171e27f1', 'lock_artifact_count': 96, 'torch_cuda_available_at_lock_capture': False, 'nvidia_smi_available_at_lock_capture': False}

## Decisive remaining gates

1. genuine two-annotator plus adjudicator natural candidate validation on FANToM and OpenToM
2. authorized natural scoring under the frozen four-model panel
3. a preregistered benchmark/model-selection or screening utility change
4. no-refit FANToM-to-OpenToM option-free generation prediction

## Boundary

Controlled bridge results remain model-conditional; no universal source-routing or oral/best-paper claim is licensed until the natural human and held-out prediction gates pass.
