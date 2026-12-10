# GPU / ModelScope diagnostic (2026-11-22)

This is an engineering diagnostic, not claim-eligible scientific evidence.

## Environment

- GPU: NVIDIA GeForce RTX 5060 Ti (16,311 MiB)
- Driver: 595.99.02
- CUDA reported by `nvidia-smi`: 13.2
- PyTorch: 2.8.0+cu128
- `torch.cuda.is_available()`: `True`
- CUDA device: `cuda:0`, compute capability `(12, 0)`

## Third-party mirror check

`scripts/download_phi35_modelscope.py` was rerun against ModelScope
(`LLM-Research/Phi-3.5-mini-instruct`) with resumable downloads. ModelScope
reported that the existing snapshot was complete and reusable at
`runs/coling2027_frozen_model_panel_20261008/phi35_model` (about 7.2 GB).
No weights were modified.

## GPU execution check

The local snapshot loaded successfully on `cuda:0` in bfloat16. A real forward
pass with `use_cache=False` completed with logits shape `(1, 8, 32064)` and
CUDA allocation about 7.65 GB.

The standard `generate()` path failed before decoding because the snapshot's
custom `modeling_phi3.py` expects the removed `DynamicCache.seen_tokens`
attribute in the installed Transformers version. This is a Transformers/model
wrapper compatibility issue, not a GPU or mirror failure. Until the wrapper is
patched or a compatible Transformers version is pinned, Phi generation runs
must use a compatibility path (or remain unclaimed); the forward/scoring path
itself is GPU-available.
