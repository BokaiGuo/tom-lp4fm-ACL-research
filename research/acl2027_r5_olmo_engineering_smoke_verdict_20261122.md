# R5 OLMo 2 engineering smoke: verdict (2026-11-22)

**Status:** exploratory engineering smoke, `real_data_exploratory_smoke`,
`claim_eligible=false`. Not a gate result. Not authorized scoring.

## What ran

- Checkpoint: `olmo2_7b_pretrain_step232000`
  (`allenai/OLMo-2-1124-7B`, branch `stage1-step232000-tokens974B`, commit
  `10934c20c36a`). All 14 files (29.2 GB, fp32 on disk) matched the hub LFS
  sha256 before loading.
- Bank: natural-wording Experiment B (`experiment_b_banks.jsonl`, sha256
  `1f70323e52a4…`), 48 discovery rows, 4 per cell across all 12 cells.
- Runner: `scripts/run_acl2027_r5_olmo_panel_scoring.py --engineering-smoke`,
  reusing the primary runner's `score_candidate_batch`: raw prompt, no chat
  template, candidate plus newline, no length normalization, microbatch 1.

## Engineering findings

| Setting | Off-GPU modules | Peak GPU memory | Wall time (48 rows) |
|---|---|---|---|
| `--gpu-memory-fraction 0.90` | `model.layers.31`, `model.norm`, `lm_head`, rotary | 13.25 GiB | 41.2 s |
| `--gpu-memory-fraction 0.97` | none | 13.84 GiB | 36.1 s |

- Scores from the two settings are identical (max absolute difference 0.0) and
  every winner matches. 0.97 is now the runner default.
- Loaded parameters are uniformly bfloat16, not quantized, and all have
  `requires_grad=False`.
- All scores are finite; no ties; all candidates have equal token counts.
- Rough throughput: about 0.75 s per row, so about 3.6 h for one full
  Experiment B bank (17,280 rows) per checkpoint. This is an estimate from 48
  rows.

## All seven checkpoints (2026-11-23)

Same bank (sha256 `1f70323e52a4…`), same 48 discovery rows (4 per cell),
`--gpu-memory-fraction 0.97`, every file sha256-verified before loading.

| Checkpoint | Commit | Weights | On disk | Peak GPU | Time (48 rows) |
|---|---|---|---|---|---|
| `olmo2_7b_pretrain_step232000` | 10934c20c36a | safetensors | 29.2 GB | 13.84 GiB | 36.1 s |
| `olmo2_7b_pretrain_step464000` | 6ecc78768271 | safetensors | 29.2 GB | 13.84 GiB | 35.9 s |
| `olmo2_7b_pretrain_step696000` | acbd2e1e493f | safetensors | 29.2 GB | 13.84 GiB | 35.9 s |
| `olmo2_7b_base` | 7df9a82518af | safetensors | 29.2 GB | 13.84 GiB | 35.7 s |
| `olmo2_7b_sft` | 1de02c017511 | pickle `.bin` | 14.6 GB | 13.84 GiB | 35.9 s |
| `olmo2_7b_dpo` | e34ea60adff2 | pickle `.bin` | 14.6 GB | 13.84 GiB | 35.5 s |
| `olmo2_7b_instruct_rlvr` | 470b1fba1ae0 | safetensors | 14.6 GB | 13.84 GiB | 35.5 s |

- No module was placed off the GPU for any checkpoint. All scores are finite
  and no row is a tie.
- SFT and DPO ship pickle `.bin` shards. The runner loads them with
  `weights_only=True`, so only tensors are deserialized. Loading reported no
  missing or unexpected weights.
- At about 0.75 s per row, one full pass over the four banks (57,376 rows) is
  about 12 h per checkpoint, about 84 h for the panel. Estimate from 48 rows.

## Boundary

The winner counts from this slice are not reported as a result: 48 rows, one
checkpoint, discovery only, and no authorization. Full R5 scoring needs the
externally timestamped authorization checked by the runner.
