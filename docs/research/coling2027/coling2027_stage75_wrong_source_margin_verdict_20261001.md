# Stage 75 wrong-source margin verdict

This is a research-only verdict. The manuscript and submission package were not opened or modified.

## Prespecified 1.5× odds-margin stress point

| Checkpoint/profile | Original hidden rate | Robust rate [95% world-bootstrap interval] | Retention | Median wrong-source odds | Status |
|---|---:|---:|---:|---:|---|
| Qwen2.5-7B Instruct | 12.36% | 10.28% [6.25%, 14.44%] | 83.1% | 5.47× | positive_margin_replication |
| Qwen2.5-7B Base | 9.31% | 4.44% [1.39%, 8.89%] | 47.8% | 1.47× | positive_margin_replication |
| Llama-3.2-3B Instruct | 24.31% | 21.11% [12.36%, 30.14%] | 86.9% | 6.26× | positive_margin_replication |
| DeepSeek-R1-Distill-Qwen-7B | 13.06% | 10.42% [5.83%, 17.23%] | 79.8% | 2.82× | positive_margin_replication |
| Qwen2.5-3B Instruct | 17.08% | 14.44% [5.56%, 25.00%] | 84.6% | 2.79× | positive_margin_replication |
| Mistral-7B v0.3 · vocab A | 2.78% | 1.67% [0.42%, 3.33%] | 60.0% | 1.82× | positive_margin_replication |
| Mistral-7B v0.3 · vocab B | 10.56% | 7.78% [3.47%, 12.92%] | 73.7% | 2.61× | positive_margin_replication |

## Interpretation boundary

The zero-threshold rates exactly reproduce the existing complete-sequence hidden wrong-source rates. The 1.5× status is assigned per named checkpoint/profile; no pooled family estimate is used. Positive margins show behavioral score separation, not calibrated probabilities or an internal causal mechanism.

## Artifacts

- Full margin curve: `results/coling2027/stage75_wrong_source_margin_20261001/wrong_source_margin_curve.csv`
- Hidden-case summaries: `results/coling2027/stage75_wrong_source_margin_20261001/hidden_margin_summary.csv`
- Primary statuses: `results/coling2027/stage75_wrong_source_margin_20261001/primary_margin_status.csv`
- Figure: `results/coling2027/stage75_wrong_source_margin_20261001/wrong_source_margin_curve.pdf`
