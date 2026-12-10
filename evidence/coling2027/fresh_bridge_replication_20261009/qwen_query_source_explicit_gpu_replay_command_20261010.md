# GPU replay: explicit queried-belief target

The host GPU was made visible through `nvidia-modprobe`; PyTorch then reported
`torch.cuda.is_available()=True` and `NVIDIA GeForce RTX 5060 Ti`. NVML still
reported a userspace/kernel mismatch (595.99 vs 595.84), so that diagnostic is
retained as an environment caveat. CUDA inference itself completed.

```bash
python3 scripts/run_typed_generation_bridge.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_scores.csv \
  --expected-input-sha256 b3faec83d28e4290c3b0bf12b6958848e7b1bb2f532ca9886d2d8f9ceaaf250b \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_explicit_target_generations.csv \
  --model runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
  --offload-folder runs/coling2027_fresh_bridge_replication_20261009/qwen_query_aligned_explicit_target_offload \
  --gpu-memory 12GiB --cpu-memory 24GiB --checkpoint-every 20 \
  --max-new-tokens 4 --batch-size 1 --num-beams 1 \
  --instruction-variant query_source_explicit --resume
```

Completed: 720/720 unique rows, 1,587.2 seconds, no runtime failure.

