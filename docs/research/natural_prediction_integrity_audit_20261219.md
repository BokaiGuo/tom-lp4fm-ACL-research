# Frozen natural candidate prediction pipeline audit

The score runner validates persisted rows against the current manifest, model, panel, scorer and batch size before loading weights. It rejects duplicate IDs, mismatched rows and nonfinite saved scores. Existing files require explicit resume. Pre-fix partial runs lack the scorer and batch-size identity fields, so use a fresh output path for those runs.

The prediction table now matches the strict full-set decision rule used by the candidate-audit analysis. A queried belief tied for best does not pass full-set correctness. Each model must supply paired interface scores, one greedy generation per candidate and the four distinct human-validated rewrite cells. Missing rewrite scores cause a data error because the frozen feature is defined from those scores.

The predictor checks the assembled table hash and exact construction-ID, dataset and cluster membership against the frozen registry. All panel models must share the adjudicated item set. Call the predictor with `--input` and `--table-decision` from the same table-builder run. Regression tests perturb simulated OpenToM outcomes and features and confirm the binary and source-class fitted parameters are unchanged while test statistics change.

All checks in this audit use code, manifests or synthetic fixtures. This does not supply genuine human validation, external registration, model scores or OpenToM prediction outcomes. The preregistered sample roles, estimands and thresholds remain in effect.
