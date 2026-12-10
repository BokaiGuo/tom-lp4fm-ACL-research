# Prospective generic-distractor cross-model verdict

Date: 2026-10-08
Decision: `general_pairwise_top1_blind_spot_only`

| Model | Evidence | Other-agent - generic focal capture | Other-agent - object focal capture | Frozen gate |
|---|---|---:|---:|---:|
| Qwen2.5-7B-Instruct (8-bit) | partial | 5.63% [3.85%, 7.50%] | 6.35% [4.58%, 8.23%] | false |
| Llama-3.2-3B-Instruct (float16) | final | -19.79% [-23.96%, -15.73%] | 1.77% [-0.73%, 4.38%] | false |

The independent unit is the world. Intervals are 20,000-resample percentile
bootstrap intervals over worlds, carrying all conditions, rotations, and
surfaces together. The frozen gate additionally requires positive effects in
both surfaces, all three template families, all four candidate sets, and every
leave-one-world-out estimate.

Cross-model source-specific gate: `false`.

If false, the scientific conclusion is the general pairwise-versus-top-1
evaluation blind spot. A passing single checkpoint may be reported only as a
model-conditional behavioral result; checkpoint expansion is not used to rescue
portability. No result identifies an internal source representation, causal
routing, human-like theory of mind, or a universal model-family law.

Evidence pointers:

- Qwen analysis: `runs/coling2027_generic_distractor_20261008/qwen25_7b_instruct_8bit_analysis.json`
- Llama analysis: `runs/coling2027_generic_distractor_20261008/llama32_3b_instruct_fp16_analysis.json`
- Machine-readable verdict: `runs/coling2027_generic_distractor_20261008/cross_model_verdict.json`
- Frozen protocol: `docs/research/coling2027_generic_distractor_protocol.md`
