# Research-asset lock rebuild

This lock covers the controlled fresh bridge, the completed three-model
generation analysis, the Phi partial recovery file, the format-robustness
protocol status, and the research-only audit pack. It intentionally records
the current CUDA visibility state separately from the earlier GPU-backed lock.

The natural human annotation gate remains external and is not represented by
empty or synthetic annotation rows.

The location-only robustness bridge was run on the host GPU because the
sandbox had no `/dev/nvidia*` nodes. A batch-size-4 implementation was checked
against the original single-row runner on 10 Qwen rows (identical generation
text and mapped source kind) before resuming the full bridge. All four outputs
contain 720 rows; the robustness gate fails on Mistral's 88.75% mapping rate.

```text
python3 scripts/build_research_environment_lock.py --output results/coling2027/reproducibility_lock_20261009/research_environment_lock_refresh.json --requirements-output results/coling2027/reproducibility_lock_20261009/requirements-refresh.lock ...
```
