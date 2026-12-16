# Stage 75: wrong-source margin robustness protocol

Status: frozen before computing the cross-checkpoint margin distributions.

This is a research-only diagnostic. It does not edit or inspect the manuscript or a submission package.

## Reviewer rival

The hidden wrong-source rate may be driven by exact or near ties: a typed competitor can win by an arbitrarily small score difference while the binary metric still calls the answer correct. Existing tie-excluded analyses remove exact equality but do not quantify how much wrong-source capture survives a prespecified positive log-probability margin.

## Research question

Under the same complete two-token sequence interface, how much binary-correct/typed-wrong capture remains when the winning wrong source must exceed the queried-belief candidate by a prespecified odds ratio?

## Frozen inputs

Each file contains 720 unique score rows over 20 crossed worlds. Candidate sequences are two tokens and use summed autoregressive sequence log probability.

| Checkpoint/profile | Frozen score file | SHA-256 |
|---|---|---|
| Qwen2.5-7B Instruct | `runs/coling2027_multitoken_robustness_20260930/multitoken_sequence_scores.csv` | `79dd37c023c5ac051d86b1430ec14b8ee03d48c461ee26db0c1c95f485dafeb7` |
| Qwen2.5-7B Base | `runs/stage61_qwen25_base_multitoken_20260930/qwen25_base_multitoken_scores.csv` | `0b5066e3087121a5157a5abd95dd4427bacc25b77a7efe201444ff641a88c364` |
| Llama-3.2-3B Instruct | `runs/stage70_llama_multitoken_20261001/llama32_3b_multitoken_scores.csv` | `ae17da677aa5ad9b711fe9a0c3aa5ea92b793b8bc379812e0839453226176e37` |
| DeepSeek-R1-Distill-Qwen-7B | `runs/stage71_deepseek_multitoken_20261001/deepseek_r1_distill_qwen_7b_multitoken_scores.csv` | `54c3edde47e8fb8698fed13fb3abcbd0146d769fc2c7b7e0c5176fa9e543eb5f` |
| Qwen2.5-3B Instruct | `runs/stage73_qwen25_3b_multitoken_20261001/qwen25_3b_multitoken_scores.csv` | `564c2e62845234bfb24fd83f9ee0d3987236d018207121ff36c7c4ba9acf841e` |
| Mistral-7B-Instruct-v0.3, vocabulary A | `runs/stage72_mistral_multitoken_20261001/mistral7b_instruct_v03_multitoken_scores.csv` | `b3918bd84add37a664722408956b7bcc5653d8968e015a705cb432e85e0a0100` |
| Mistral-7B-Instruct-v0.3, vocabulary B | `runs/stage74_mistral_lexical_profile_20261001/mistral7b_lexical_b_scores.csv` | `22c905cff1cceca3cb9ad8cad25f71cbcf5c5cd1bd25f889d9806c921cf9be22` |

## Estimands

For each row, let

`m = max(other-agent log probability, object-distractor log probability) - queried-belief log probability`.

A row is margin-robust hidden wrong-source capture at threshold `tau` when:

1. queried belief outranks reality;
2. a non-reality typed competitor outranks queried belief; and
3. `m > tau`.

For each checkpoint/profile and threshold, report:

- robust hidden rate: qualifying rows divided by all 720 rows;
- world-bootstrap 95% interval for that rate;
- retention: qualifying rows divided by original hidden wrong-source rows;
- source composition of the qualifying winner;
- hidden-case margin median, interquartile range, and maximum.

The independent unit is the crossed world. Bootstrap resampling uses 20,000 resamples of the 20 worlds with deterministic per-profile seeds.

## Prespecified margin curve

Thresholds are expressed as an odds advantage of the wrong source over queried belief:

| Odds ratio | Log-probability margin `tau` |
|---:|---:|
| 1.00 | `ln(1.00) = 0` |
| 1.10 | `ln(1.10)` |
| 1.25 | `ln(1.25)` |
| 1.50 | `ln(1.50)` |
| 2.00 | `ln(2.00)` |
| 3.00 | `ln(3.00)` |

The 1.50 odds-ratio threshold is the primary reviewer stress point. The full curve must be reported; it may not be replaced after observing results.

## Gates and interpretation

For each named checkpoint/profile independently:

- `positive_margin_replication`: the 95% world-bootstrap lower bound at odds ratio 1.50 is above zero;
- `observed_but_unresolved`: at least one row survives but the lower bound includes zero;
- `near_tie_only_at_primary_threshold`: no row survives odds ratio 1.50.

The overall measurement claim is strengthened only for the named profiles passing `positive_margin_replication`. Failure or unresolved status narrows that profile's evidence and must remain visible. No pooled model-family estimate will be computed.

## Validity checks

- exactly 720 unique stimulus IDs and 20 crossed worlds per input;
- all four candidate scores finite;
- all candidate strings unique;
- score type is summed sequence log probability;
- stored winner equals the recomputed four-way argmax;
- the zero-threshold robust rate equals the existing exact-tie-excluded hidden rate;
- source-file hashes match this protocol.

## Claim boundary

This audit concerns behavioral score separation at the answer interface. It cannot establish calibrated probabilities, an internal causal source-selection mechanism, arbitrary-vocabulary invariance, natural-language prevalence, causal instruction-tuning effects, or population-level model-family generality.
