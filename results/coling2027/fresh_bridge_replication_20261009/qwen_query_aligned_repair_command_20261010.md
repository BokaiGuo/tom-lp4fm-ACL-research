# Query-aligned generation repair commands

```bash
python3 scripts/build_query_aligned_generation_subset.py \
  --input runs/stage69_query_aligned_control_20261001/qwen25_7b_query_aligned_scores.csv \
  --prompt-manifest runs/stage69_query_aligned_control_20261001/manifest.jsonl \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_scores.csv \
  --decision results/coling2027/fresh_bridge_replication_20261009/qwen_query_aligned_subset_decision.json

python3 scripts/run_typed_generation_bridge.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_scores.csv \
  --expected-input-sha256 b3faec83d28e4290c3b0bf12b6958848e7b1bb2f532ca9886d2d8f9ceaaf250b \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_generations.csv \
  --model runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
  --offload-folder runs/coling2027_fresh_bridge_replication_20261009/qwen_query_aligned_offload_12g \
  --gpu-memory 12GiB --cpu-memory 24GiB --checkpoint-every 20 \
  --max-new-tokens 4 --batch-size 2 --num-beams 1 \
  --instruction-variant frozen --resume
```
