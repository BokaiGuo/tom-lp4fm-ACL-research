# Stage 69 query-aligned control verdict

Date: 2026-10-01

Decision: `stage69_query_aligned_measurement_gap_replicated`

## Provenance repair

The first queued audit is invalid. A slower manifest builder overwrote the file after Qwen had read it, so Qwen and the original Llama run scored different prompt text despite sharing all 11,520 stimulus IDs. Only 1,440 prompt hashes match across those two manifest versions. The invalid audit remains retained as provenance and must not be used for numerical claims.

The authoritative repair reconstructs the exact manifest used by Qwen (`69fd31ca0c3e48cb672c0f4d7815d505ad9e225c77c01cdc7d0243c87ed9bc7e`) and reruns Llama on it. Qwen and repaired Llama each match that manifest on 11,520/11,520 prompt hashes.

## Authoritative results

| Model | Binary | Typed | Hidden wrong-source | 95% world CI | Conflict - aligned | 95% world CI |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 64.56% | 57.41% | 7.14% | [6.26%, 8.05%] | 1.78% | [1.23%, 2.32%] |
| Llama-3.2-3B-Instruct | 72.58% | 46.64% | 25.94% | [23.87%, 28.00%] | 0.95% | [-0.15%, 2.05%] |

Both query-aligned hidden-gap confidence intervals exclude zero. The Qwen conflict amplification gate passes after Holm correction; the Llama gate does not.

## Claim boundary

Allowed: Binary belief-versus-reality evaluation misses typed wrong-source capture even when instruction and query both target the queried belief, replicated in the named Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct checkpoints.

Secondary: Explicit source conflict adds a small reliable amplification for Qwen2.5-7B-Instruct, but not for Llama-3.2-3B-Instruct.

Forbidden: internal causal source selection, arbitrary-vocabulary invariance, natural-language prevalence, and universal model-family generality.

This is an internal research verdict. No manuscript source or submission package was created, inspected, or modified.
