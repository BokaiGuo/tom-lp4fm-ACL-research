#!/usr/bin/env python3
"""Verify that the frozen Phi-3.5 snapshot performs an offline BF16 CUDA forward."""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "runs/coling2027_frozen_model_panel_20261008/phi35_model"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to record a GPU smoke pass")

    model_path = Path(args.model).resolve()
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()

    prompt = "Alice put the book in the drawer. Where is the book?"
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded = {name: value.to("cuda:0") for name, value in encoded.items()}
    torch.cuda.reset_peak_memory_stats(0)
    with torch.inference_mode():
        outputs = model(**encoded, use_cache=False)
    logits = outputs.logits
    torch.cuda.synchronize(0)

    passed = bool(
        logits.is_cuda
        and logits.dtype == torch.bfloat16
        and torch.isfinite(logits).all().item()
        and tuple(logits.shape[:2]) == tuple(encoded["input_ids"].shape)
        and logits.shape[-1] == config.vocab_size
    )
    if not passed:
        raise RuntimeError("BF16 CUDA forward completed but failed output invariants")

    report = {
        "decision": "phi35_modelscope_runtime_verified",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "offline_only": True,
        "model_type": config.model_type,
        "architecture": config.architectures,
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_size": len(tokenizer),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "python_version": platform.python_version(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "parameter_dtype": str(next(model.parameters()).dtype),
        "logits_dtype": str(logits.dtype),
        "input_shape": list(encoded["input_ids"].shape),
        "logits_shape": list(logits.shape),
        "all_logits_finite": bool(torch.isfinite(logits).all().item()),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(0),
        "bf16_cuda_forward_passed": passed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
