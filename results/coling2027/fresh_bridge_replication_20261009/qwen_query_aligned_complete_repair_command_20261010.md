# Query-aligned complete-sequence repair commands

Research-asset command record.  This does not modify the manuscript or the
frozen source-conflict bridge.

The complete score replay used the frozen 720-row query-aligned manifest with
bf16, `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, a 12 GiB GPU budget, one-row batches,
and CPU offload.  The host still reported an NVML driver/library mismatch, but
the no-cache allocator workaround completed all rows.

```bash
PYTORCH_NO_CUDA_MEMORY_CACHING=1 python scripts/score_sequence_logprobs.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_manifest.jsonl \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_complete_scores.csv \
  --model runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
  --dtype bfloat16 --gpu-memory 12GiB --cpu-memory 24GiB \
  --offload-folder runs/coling2027_fresh_bridge_replication_20261009/qwen_query_aligned_offload_12g \
  --checkpoint-every 20 --row-batch-size 1 \
  --expected-input-sha256 2acd5eae2fdbb9e056450c30d0bba0a51642bad79bd153f9bef7a0a8b797dc6b \
  --resume
```

The merged score/generation file was then analyzed with:

```bash
python scripts/merge_score_generation_rows.py \
  --scores runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_complete_scores.csv \
  --generations runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_generations.csv \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_complete_merged.csv

python scripts/analyze_generation_interface_strata.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_complete_merged.csv \
  --output results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_stage69_20world_complete_interface_strata.json
```

The complete replay is valid for a query-aligned, model-conditional repair
diagnostic.  Its pooled positive prediction gate remains closed because the
world-bootstrap confidence interval crosses zero.
