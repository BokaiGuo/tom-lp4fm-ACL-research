#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import CORE_INFO_LEVELS, INFO_LEVELS, generate_stimuli, write_jsonl


def _csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _csv_int(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def load_tokenizer(name_or_path: str | None):
    if not name_or_path:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required when --tokenizer is set. "
            "Install transformers or omit --tokenizer for approximate counting."
        ) from exc
    return AutoTokenizer.from_pretrained(name_or_path, use_fast=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate length-matched false-belief ToM stimuli."
    )
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--n-items", type=int, default=20, help="Items per item type.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--split", default="test", choices=["test", "probe_train", "train"])
    parser.add_argument(
        "--item-types",
        default="false_belief",
        help="Comma-separated item types: false_belief,true_belief,told_belief",
    )
    parser.add_argument(
        "--pressure-types",
        default="easy",
        help=(
            "Comma-separated pressure types: easy,role_decoy,object_decoy,"
            "role_object_decoy. Hard pressure types currently require false_belief."
        ),
    )
    parser.add_argument(
        "--info-levels",
        default=",".join(CORE_INFO_LEVELS),
        help=(
            "Comma-separated info levels. Default is the narrow L0-L3 setup; "
            f"available levels: {','.join(INFO_LEVELS)}."
        ),
    )
    parser.add_argument(
        "--lengths",
        default="256,1024,2048",
        help="Comma-separated target prompt lengths in tokens.",
    )
    parser.add_argument(
        "--shots",
        default="0",
        help="Comma-separated k-shot values. Default keeps the prototype zero-shot.",
    )
    parser.add_argument(
        "--padding-types",
        default="neutral",
        help="Comma-separated padding types: neutral,dots,shuffled_neutral",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional HF tokenizer name/path for exact token counts.",
    )
    parser.add_argument(
        "--allow-multitoken-answers",
        action="store_true",
        help=(
            "Generate rows even if an answer candidate is not a single next token. "
            "Default enforces the plan's single-token answer constraint."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = load_tokenizer(args.tokenizer)
    rows = generate_stimuli(
        n_items=args.n_items,
        seed=args.seed,
        split=args.split,
        item_types=_csv(args.item_types),
        pressure_types=_csv(args.pressure_types),
        info_levels=_csv(args.info_levels),
        context_lengths=_csv_int(args.lengths),
        shots_values=_csv_int(args.shots),
        padding_types=_csv(args.padding_types),
        tokenizer=tokenizer,
        require_single_token_answers=not args.allow_multitoken_answers,
    )
    write_jsonl(rows, Path(args.output))
    exact = sum(1 for row in rows if row.context_length_hit)
    print(
        f"wrote {len(rows)} stimuli to {args.output} "
        f"({exact}/{len(rows)} exact target lengths)"
    )


if __name__ == "__main__":
    main()
