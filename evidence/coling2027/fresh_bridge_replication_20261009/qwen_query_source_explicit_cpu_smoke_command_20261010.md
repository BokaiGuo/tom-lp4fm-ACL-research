# CPU smoke command: explicit queried-belief target

This is an exploratory interface smoke test. It keeps the frozen 720-row
query-aligned score input and changes only the answer suffix. It is not a
replacement for the preregistered GPU bridge.

```bash
python3 scripts/run_typed_generation_bridge.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_scores.csv \
  --expected-input-sha256 b3faec83d28e4290c3b0bf12b6958848e7b1bb2f532ca9886d2d8f9ceaaf250b \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen_query_source_explicit_cpu_8_smoke.csv \
  --model runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
  --offload-folder /tmp/qwen_query_source_explicit_cpu_8_smoke_offload \
  --dtype float16 --cpu-memory 20GiB --checkpoint-every 2 --batch-size 1 \
  --num-beams 1 --max-new-tokens 4 \
  --instruction-variant query_source_explicit --max-items 8 --cpu-only
```

The process was stopped after the first checkpoint because the host has no
usable GPU and CPU generation entered a multi-minute-per-row path. The output
therefore contains two completed paired rows, not eight.

