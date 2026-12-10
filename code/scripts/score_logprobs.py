#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.scoring import (
    aggregate_scores,
    score_candidate_logprobs,
    score_mock,
    score_with_transformers,
)


def parse_max_memory(value: str | None) -> dict[int | str, str] | None:
    if not value:
        return None
    parsed: dict[int | str, str] = {}
    for entry in value.split(","):
        key, separator, limit = entry.strip().partition("=")
        if not separator or not key or not limit:
            raise ValueError(
                "--max-memory entries must use KEY=VALUE, for example 0=12GiB,cpu=48GiB"
            )
        parsed[int(key) if key.isdigit() else key] = limit
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score ToM stimuli with belief-vs-reality next-token logprobs."
    )
    parser.add_argument("--input", required=True, help="Stimulus JSONL from generate_stimuli.py.")
    parser.add_argument("--output", required=True, help="Per-stimulus score CSV.")
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional grouped summary CSV.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="HF causal LM name/path. Required unless --mock is set.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional transformers device_map, e.g. auto. Skips model.to(device).",
    )
    parser.add_argument(
        "--max-memory",
        default="",
        help="Optional Accelerate memory map, for example 0=12GiB,cpu=48GiB.",
    )
    parser.add_argument(
        "--offload-folder",
        default=None,
        help="Optional folder for Accelerate disk offload.",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Load model with bitsandbytes 8-bit quantization.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load model with bitsandbytes 4-bit NF4 quantization.",
    )
    parser.add_argument(
        "--strict-single-token",
        action="store_true",
        help="Fail if any answer candidate has more than one first-answer token.",
    )
    parser.add_argument(
        "--include-prompt",
        action="store_true",
        help="Include full prompt text in the score CSV. Off by default to keep CSV small.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Rewrite the score CSV after every N newly scored rows.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete stimulus_ids already present in the output CSV.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Dependency-free smoke scoring with deterministic synthetic logprobs.",
    )
    parser.add_argument(
        "--from-logprobs",
        action="store_true",
        help=(
            "Score a JSONL file that already contains candidate next-token "
            "logprobs. Text-only completions are intentionally unsupported."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mock and args.from_logprobs:
        raise SystemExit("Use only one of --mock or --from-logprobs.")
    if args.mock:
        rows = score_mock(
            input_path=args.input,
            output_path=args.output,
            max_items=args.max_items,
            include_prompt=args.include_prompt,
        )
    elif args.from_logprobs:
        rows = score_candidate_logprobs(
            input_path=args.input,
            output_path=args.output,
            model_name=args.model or "external-logprob-output",
            max_items=args.max_items,
            include_prompt=args.include_prompt,
        )
    else:
        if not args.model:
            raise SystemExit("--model is required unless --mock is set.")
        rows = score_with_transformers(
            input_path=args.input,
            output_path=args.output,
            model_name_or_path=args.model,
            batch_size=args.batch_size,
            device=args.device,
            dtype=args.dtype,
            device_map=args.device_map,
            max_memory=parse_max_memory(args.max_memory),
            offload_folder=args.offload_folder,
            load_in_8bit=args.load_in_8bit,
            load_in_4bit=args.load_in_4bit,
            max_items=args.max_items,
            strict_single_token=args.strict_single_token,
            include_prompt=args.include_prompt,
            checkpoint_every=args.checkpoint_every,
            resume=args.resume,
        )
    print(f"wrote {len(rows)} scored rows to {args.output}")
    if args.summary_output:
        summary = aggregate_scores(args.output, args.summary_output)
        print(f"wrote {len(summary)} summary rows to {args.summary_output}")


if __name__ == "__main__":
    main()
