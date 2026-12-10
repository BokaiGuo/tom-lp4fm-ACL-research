# Exploratory explicit-target generation repair

This is a queued research-asset intervention; it does not replace the frozen
generation bridge.  It keeps the 720-row query-aligned score rows and model
fixed, changing only the answer suffix.

```bash
python scripts/run_typed_generation_bridge.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_scores.csv \
  --expected-input-sha256 b3faec83d28e4290c3b0bf12b6958848e7b1bb2f532ca9886d2d8f9ceaaf250b \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_explicit_target_generations.csv \
  --model runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
  --offload-folder runs/coling2027_fresh_bridge_replication_20261009/qwen_query_aligned_explicit_target_offload \
  --gpu-memory 12GiB --cpu-memory 24GiB --checkpoint-every 20 \
  --max-new-tokens 4 --batch-size 1 --num-beams 1 \
  --instruction-variant query_source_explicit --resume
```

The intervention is intentionally not scored in the current environment: the
host CUDA/NVML mismatch prevents a valid complete Qwen replay.  A future run
must compare it against the frozen query-aligned suffix on the same 720 rows,
then re-run `scripts/analyze_generation_interface_strata.py` without changing
the pooled gate.
