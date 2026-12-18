# P131 Option-Free ToMi Run

Reproducible inference-only package is in [scripts/tomi_option_free_eval/](../../../scripts/tomi_option_free_eval/).

Design, inputs, and scoring rules are documented in [docs/research/acl2027_p131_design_20261218.md](../../../docs/research/acl2027_p131_design_20261218.md). The official ToMi story archive is available in `third_party/benchmarks/tomi/` and is SHA-256 verified by the runner.

This is an exploratory continuation. Model weights are not included. The archived option-free generation files, chunk manifest, and paired analysis are included to inspect this result row by row. The full input prompts can be regenerated from the pinned ToMi archive and the published runner.

- [`analysis.json`](analysis.json) contains the frozen mapping rule, paired estimates, coverage, and story-level results.
- [`role_analysis.json`](role_analysis.json) reports the two characters' accuracies separately and checks whether the model difference is concentrated on the non-moving character.
- [`provenance.json`](provenance.json) records model revisions and input/output hashes.
- Each model's `scores.jsonl`, `progress.json`, and `chunks/` preserve the generated token IDs, decoded answers, and resumable-run integrity record.
- The interpretive report is [`acl2027_p131_verdict_20261218_zh.md`](../../../docs/research/acl2027_p131_verdict_20261218_zh.md).
