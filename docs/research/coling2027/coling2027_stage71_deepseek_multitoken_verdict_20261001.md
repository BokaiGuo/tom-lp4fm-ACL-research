# Stage 71: DeepSeek complete-sequence verdict

Decision: `stage71_deepseek_multitoken_measurement_gap_validated`

## Completed evidence

- Model: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
- Scoring: summed autoregressive log probability of the complete two-token answer
- Rows: 720/720 unique and finite
- Independent worlds: 20
- Parent groups: 120
- Exact prompt lengths: 720/720 at 1,024 or 2,048 tokenizer tokens
- Exact candidate lengths: four distinct two-token candidates in all 720 rows

The audit was rerun deterministically. The source summary and topology table
retained SHA256 values `87fde60e...` and `67e2ecf5...`, respectively. The full
test suite also passed: 54 passed and 2 skipped.

## Primary result

| Metric | Estimate | 95% world-bootstrap CI |
|---|---:|---:|
| Binary correct | 79.86% | descriptive |
| Typed correct | 66.81% | descriptive |
| Binary-correct but typed-wrong | 13.06% | [7.92%, 20.14%] |

The prespecified primary gate passes because the lower confidence bound for
hidden wrong-source capture is above zero. Binary belief-versus-reality scoring
therefore misses typed wrong-source winners under this fixed complete two-token
interface in the named DeepSeek checkpoint.

## Frozen secondary topology diagnostics

| Linguistic axis | Complete-sequence gamma | 95% world-bootstrap CI | Directional CI |
|---|---:|---:|---:|
| Description order | 1.081 | [0.618, 1.510] | excludes zero |
| Reference form | -0.265 | [-1.007, 0.420] | crosses zero |
| Negation/evidential wording | -0.879 | [-1.342, -0.399] | excludes zero |

Description order has the same positive direction as the focal Qwen
complete-sequence result. Negation/evidential wording excludes zero but reverses
the focal Qwen direction. Reference form remains unresolved. Thus this run does
not support a claim that both previously central topology axes jointly transport
across checkpoints.

## Claim boundary

The result supports an additional named-checkpoint replication of the behavioral
measurement gap under complete two-token scoring. It does not establish an
independent architecture-family replication: this DeepSeek checkpoint uses a
Qwen-family backbone and tokenizer. It also does not establish arbitrary-
vocabulary invariance, natural-language prevalence, internal causal source
selection, or causal effects of distillation or instruction tuning.

This verdict is research-only. No manuscript or submission-package file was
modified.
