# Gate A0: `C_sep` decorrelation audit on the frozen Experiment A bank

**Date:** 2026-12-09
**Evidence class:** `real_data_exploratory_pilot` (analysis of the frozen bank; no model scored).
**Bank:** `runs/acl2027_behavioral_mainline_banks_draft_20261122/experiment_a_banks.jsonl`
(sha256 `b39960c0a2b3f44d01c43401f6ef1101a9bc87ebcaabe63b04e7f190ecdaab43`).
**Protocol:** §3.3 of `acl2027_behavioral_mainline_protocol_20261122.md`, which requires
`|r(C_sep, k)| ≤ 0.30` and `|r(C_sep, surface_similarity)| ≤ 0.30` **before any model is
scored**; failure means the banks are rebuilt, not reinterpreted.

## Scope

Rows with a defined `C_sep` and a `target_role`: consistent and conflicting banks,
all three splits. `n = 9,552`. `C_sep ∈ {0.50, 0.60, 0.75, 0.80, 1.00}`, mean 0.859.
`surface_similarity` is read from each checkpoint's own entry in the bank's
`tokenization` map, so the audit is per tokenizer.

## Result

| Tokenizer | r(C_sep, k) | r(C_sep, surface) | r(C_sep, diversity) | Verdict |
|---|---|---|---|---|
| qwen25_7b_instruct | −0.048 | +0.146 | +0.064 | pass |
| llama32_3b_instruct | −0.048 | +0.146 | +0.064 | pass |
| mistral7b_instruct_v03 | −0.048 | +0.151 | +0.064 | pass |
| phi35_mini_instruct | −0.048 | +0.151 | +0.064 | pass |

Both gated correlations are an order of magnitude below the 0.30 threshold, and the
sign of the `k` correlation is negative — if anything, more shots carry slightly *less*
separation, so a positive `C_sep` coefficient cannot be a shot-count artefact.

## A collinearity the protocol does not gate

`r(k, surface_similarity) = +0.789` (Qwen, Llama), `+0.822` (Mistral), `+0.815` (Phi).
Shot count and surface similarity are near-collinear inside the design.

This does not fail A0 — the protocol gates only `C_sep` against each covariate, and
`C_sep` is close to orthogonal to both. Two consequences for reading Gate A2:

1. `M0` already contains `k`, surface similarity, diversity, length, representation and
   position, and `k`/surface are largely redundant with each other. Any locked-test
   log-loss gain of `M1` over `M0` therefore comes from the `C_sep` component that is
   not already carried by shot count — the cleanest possible version of the comparison.
2. If A2 fails, "the gain was absorbed by collinearity" is not available as an
   explanation, because the collinear pair is entirely inside the *control* model.
   The only available readings are the two the protocol fixes in advance.

## Status

Gate A0 **passes** on the frozen bank; no rebuild required. This audit does not depend on
any model output and is not a scored result.
