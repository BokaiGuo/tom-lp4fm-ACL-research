# Qwen beam-search sensitivity command

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/run_typed_generation_bridge.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_location_only_bridge_merged.csv \
  --expected-input-sha256 1d73e642029addbf6d0b9f15f330036b06b69b61046412f966e0620ab7f988e6 \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_location_only_beam4_full12g_generations.csv \
  --model runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
  --offload-folder runs/coling2027_fresh_bridge_replication_20261009/qwen_beam4_offload_12g_batch2 \
  --gpu-memory 12GiB --cpu-memory 24GiB --checkpoint-every 20 \
  --max-new-tokens 4 --batch-size 2 --num-beams 4 \
  --instruction-variant location_only --resume
```

The 20-row seed file was produced with the same command and configuration on
the first 20 frozen rows; the full run resumes only those validated rows.
