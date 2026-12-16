# Oral/best-paper research-asset readiness (2026-10-11)

This audit covers research assets only; it does not modify the manuscript or submission package.

## Gates

- **controlled_candidate_set_diagnostic:** `pass` — experiment_0 validated_complete plus four-model bridge complete
- **synthetic_language_intervention:** `pass` — experiment_1 validated_complete
- **four_model_controlled_bridge:** `partial_model_conditional` — {'path': '/home/gbk/code/ToM/results/coling2027/fresh_bridge_replication_20261009/four_model_generation_bridge_analysis.json', 'cross_model_gate_pass': False, 'four_architecture_complete': True}
- **natural_human_candidate_validation:** `blocked_external_human_observation` — {'FANToM_rows': 237, 'OpenToM_rows': 343, 'human_marked_eligible': 0, 'genuine_human_responses_present': False}
- **natural_benchmark_decision_utility:** `not_met_on_controlled_bridge_and_natural_scores_not_authorized` — {'benchmark_decision_reversal_observed': False, 'pairwise_selected_model': 'Mistral-7B-Instruct-v0.3', 'full_set_selected_model': 'Mistral-7B-Instruct-v0.3', 'natural_model_scoring_authorized': False}
- **cross_dataset_option_free_prediction:** `blocked_by_human_validation_and_scores` — analysis_and_dual_human_mapping_implemented_pending_inputs
- **model_identity_and_reproducibility:** `pass_runtime_identity_and_lock_current` — {'all_runtime_files_match_modelscope': True, 'lock_path': '/home/gbk/code/ToM/results/coling2027/reproducibility_lock_20261011/research_environment_lock.json', 'lock_sha256': 'b9b7fdd2f48417f2b7adcba90955ab622d91fab8fcd7ae6280b00edda7494168', 'lock_artifact_count': 14}

## Decisive remaining gates

1. genuine two-annotator plus adjudicator natural candidate validation on FANToM and OpenToM
2. authorized natural scoring under the frozen four-model panel
3. a preregistered benchmark/model-selection or screening utility change
4. no-refit FANToM-to-OpenToM option-free generation prediction

## Boundary

Controlled bridge results remain model-conditional; no universal source-routing or oral/best-paper claim is licensed until the natural human and held-out prediction gates pass.
