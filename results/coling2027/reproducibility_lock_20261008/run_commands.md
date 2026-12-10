# Research run ledger

Date: 2026-10-08. All paths are relative to `/home/gbk/code/ToM`.

## Llama FANToM semantic-demand scoring

```bash
python3 scripts/run_fantom_semantic_demand_control.py \
  --manifest runs/coling2027_fantom_source_consistency_20261006/manifest.jsonl \
  --output runs/coling2027_fantom_semantic_demand_20261008/llama32_3b_instruct_full_fp16_scores.csv \
  --model runs/stage65_llama32_3b_cross_family_20260930/model \
  --context full --batch-size 2 --checkpoint-every 120 \
  --gpu-memory 13GiB --cpu-memory 20GiB --evidence-tier final --resume
```

Acceptance: 10,440 rows, 10,440 unique score IDs, 870 sets, 12 balanced
family-by-truth-by-rotation cells with 870 rows each, and two rotations for all
5,220 set-by-family-by-truth groups.

## FANToM final analyses

Both Qwen and Llama score tables were analyzed with
`scripts/analyze_fantom_semantic_demand_control.py` and
`scripts/analyze_fantom_joint_contingency.py`, using 10,000 conversation-level
bootstrap resamples, seed 20261008, and `--evidence-tier final`. The cross-model
verdict was built with `scripts/build_fantom_semantic_demand_verdict.py`.

## Llama typed-generation bridge

```bash
python3 scripts/run_typed_generation_bridge.py \
  --input runs/stage70_llama_multitoken_20261001/llama32_3b_multitoken_scores.csv \
  --expected-input-sha256 ae17da677aa5ad9b711fe9a0c3aa5ea92b793b8bc379812e0839453226176e37 \
  --output runs/coling2027_typed_generation_bridge_20261008/llama32_3b_greedy_generations.csv \
  --model runs/stage65_llama32_3b_cross_family_20260930/model \
  --offload-folder runs/coling2027_typed_generation_bridge_20261008/offload \
  --gpu-memory 13GiB --cpu-memory 20GiB --checkpoint-every 10 \
  --max-new-tokens 4 --resume
```

Acceptance: 720 rows, 720 unique stimulus IDs, 20 crossed worlds. Output
SHA-256: `bdf03a78a0c36bd627b92abe20c57166c08e5a964850598d114d1016108f9e60`.

The cross-model verdict used 20,000 world-level bootstrap resamples and seed
20261008.
