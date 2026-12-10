# Research asset lock commands

Captured on 2026-10-09 before the next natural-human gate.

```text
.venv-figure/bin/python3 scripts/freeze_candidate_set_model_panel.py --output results/coling2027/candidate_set_program_20261008/frozen_model_panel.json --phi-revision 2fe192450127e6a83f7441aef6e3ca586c338b77
.venv-figure/bin/python3 scripts/build_research_environment_lock.py --output results/coling2027/reproducibility_lock_20261009/research_environment_lock.json --requirements-output results/coling2027/reproducibility_lock_20261009/requirements-research-lock.txt
```

The model-panel command records complete top-level local-file SHA-256 values
for every frozen model. The lock command records package versions, structured
CUDA/GPU diagnostics, and declared evidence hashes. The lock is intentionally
not a substitute for the external OSF timestamp or genuine human annotation.

Additional frozen asset preparation commands:

```text
python3 scripts/build_fresh_bridge_source.py --input runs/stage66_balanced_answer_labels_20260930/manifest.jsonl --output runs/coling2027_fresh_bridge_replication_20261009/source.jsonl --min-world 20 --max-world 39 --lexical-rotation 0
python3 scripts/build_coling_multitoken_manifest.py --input runs/coling2027_fresh_bridge_replication_20261009/source.jsonl --output runs/coling2027_fresh_bridge_replication_20261009/manifest.jsonl --decision results/coling2027/fresh_bridge_replication_20261009/manifest_decision.json --tokenizer runs/coling2027_frozen_model_panel_20261008/phi35_model --worlds 20 --candidate-tokens 3 --phrase-profile phi35_mini
python3 scripts/build_preregistration_archive_manifest.py --output results/coling2027/preregistration_archive_20261009/archive_manifest.json --input docs/research/coling2027_decision_validity_P6_P9_preregistration_20261008.md --input results/coling2027/candidate_set_program_20261008/frozen_model_panel.json --input results/coling2027/candidate_set_program_20261008/preregistration_code_dry_run.json --input scripts/dry_run_decision_validity_preregistration.py --input scripts/freeze_candidate_set_model_panel.py --input scripts/build_fresh_bridge_source.py --input scripts/build_coling_multitoken_manifest.py --input runs/coling2027_fresh_bridge_replication_20261009/source_decision.json --input results/coling2027/fresh_bridge_replication_20261009/manifest_decision.json --input results/coling2027/fresh_bridge_replication_20261009/execution_decision.json
```

The final two GPU-dependent analyses are recorded as blocked when no CUDA
device is visible: fresh-world bridge scoring/format robustness and the
bf16 legacy precision-parity rerun.
