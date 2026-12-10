#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import RAW_DESCRIPTIONS, build_descriptions, token_len


DEFAULT_PACK = Path("prompt_packs/tom_task_info_frozen_prompt_pack_qwen2.json")
DEFAULT_LEVELS = (
    "L0",
    "L1",
    "L2",
    "L3",
    "L3-mis-reality",
    "L3-mis-other-agent",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit frozen ToM prompt descriptions against a Hugging Face tokenizer. "
            "The audit verifies near-equal description lengths and single-token "
            "container answers under the answer-scoring convention."
        )
    )
    parser.add_argument(
        "--pack",
        default=str(DEFAULT_PACK),
        help="Frozen prompt-pack JSON path.",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="HF tokenizer name/path used for the open-model family.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON report path.",
    )
    parser.add_argument(
        "--max-description-spread",
        type=int,
        default=0,
        help="Allowed max-min spread for frozen description token counts.",
    )
    parser.add_argument(
        "--allow-tokenizer-download",
        action="store_true",
        help="Allow transformers to download tokenizer files if they are not cached.",
    )
    parser.add_argument(
        "--skip-generator-crosscheck",
        action="store_true",
        help="Skip checking frozen pack text against tom_experiment.stimuli constants.",
    )
    parser.add_argument(
        "--levels",
        default=None,
        help=(
            "Comma-separated levels to audit. Default keeps the original frozen "
            "Qwen prompt-pack levels."
        ),
    )
    return parser.parse_args()


def load_tokenizer(name_or_path: str, allow_download: bool) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required for tokenizer audits."
        ) from exc
    return AutoTokenizer.from_pretrained(
        name_or_path,
        use_fast=True,
        local_files_only=not allow_download,
    )


def _text_tokens(tokenizer: Any, text: str) -> dict[str, Any]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {
        "token_count": len(ids),
        "token_ids": ids,
        "tokens": tokenizer.convert_ids_to_tokens(ids),
    }


def _answer_tokens(tokenizer: Any, answer: str) -> dict[str, Any]:
    encoded = _text_tokens(tokenizer, " " + answer)
    encoded["decoded"] = tokenizer.decode(encoded["token_ids"])
    return encoded


def _load_pack(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _description_rows(
    pack: dict[str, Any],
    tokenizer: Any,
    levels: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for level in levels:
        entry = pack["levels"][level]
        raw = entry["raw_description"]
        frozen = entry["frozen_description"]
        raw_tokens = _text_tokens(tokenizer, raw + "\n\n")
        frozen_tokens = _text_tokens(tokenizer, frozen + "\n\n")
        rows.append(
            {
                "level": level,
                "raw_token_count_with_suffix": raw_tokens["token_count"],
                "frozen_token_count_with_suffix": frozen_tokens["token_count"],
                "frozen_token_count_without_suffix": token_len(frozen, tokenizer),
                "frozen_description": frozen,
            }
        )
    return rows


def _container_rows(pack: dict[str, Any], tokenizer: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split, containers in pack["container_pools"].items():
        for container in containers:
            encoded = _answer_tokens(tokenizer, container)
            rows.append(
                {
                    "split": split,
                    "container": container,
                    "answer_token_count": encoded["token_count"],
                    "answer_token_ids": encoded["token_ids"],
                    "answer_tokens": encoded["tokens"],
                    "decoded_answer_token": encoded["decoded"],
                    "single_token": encoded["token_count"] == 1,
                }
            )
    return rows


def _generator_crosscheck(
    pack: dict[str, Any],
    tokenizer: Any,
    levels: tuple[str, ...],
    skip: bool,
) -> dict[str, Any]:
    if skip:
        return {"skipped": True}

    generated = build_descriptions(levels, tokenizer)
    mismatches = []
    for level in levels:
        entry = pack["levels"][level]
        if entry["raw_description"] != RAW_DESCRIPTIONS[level]:
            mismatches.append(
                {
                    "level": level,
                    "field": "raw_description",
                    "pack": entry["raw_description"],
                    "generator": RAW_DESCRIPTIONS[level],
                }
            )
        if entry["frozen_description"] != generated[level].text:
            mismatches.append(
                {
                    "level": level,
                    "field": "frozen_description",
                    "pack": entry["frozen_description"],
                    "generator": generated[level].text,
                }
            )
    return {
        "skipped": False,
        "matches_generator": not mismatches,
        "mismatches": mismatches,
    }


def build_report(
    pack_path: Path,
    tokenizer_name: str,
    tokenizer: Any,
    max_description_spread: int,
    skip_generator_crosscheck: bool,
    levels: tuple[str, ...] = DEFAULT_LEVELS,
) -> dict[str, Any]:
    pack = _load_pack(pack_path)
    description_rows = _description_rows(pack, tokenizer, levels)
    container_rows = _container_rows(pack, tokenizer)

    description_counts = [
        row["frozen_token_count_with_suffix"] for row in description_rows
    ]
    description_spread = max(description_counts) - min(description_counts)
    non_single_containers = [
        row for row in container_rows if not row["single_token"]
    ]
    expected = pack.get("token_counting", {}).get(
        "expected_description_tokens_with_suffix"
    )
    unexpected_counts = [
        row
        for row in description_rows
        if expected is not None
        and row["frozen_token_count_with_suffix"] != expected
    ]
    crosscheck = _generator_crosscheck(
        pack=pack,
        tokenizer=tokenizer,
        levels=levels,
        skip=skip_generator_crosscheck,
    )

    failures = []
    if description_spread > max_description_spread:
        failures.append(
            {
                "check": "description_length_spread",
                "message": (
                    f"Frozen description token spread is {description_spread}, "
                    f"allowed {max_description_spread}."
                ),
            }
        )
    if unexpected_counts:
        failures.append(
            {
                "check": "expected_description_count",
                "message": (
                    "At least one frozen description does not match the pack's "
                    "expected token count."
                ),
                "rows": unexpected_counts,
            }
        )
    if non_single_containers:
        failures.append(
            {
                "check": "single_token_containers",
                "message": "At least one container answer is not a single token.",
                "rows": non_single_containers,
            }
        )
    if not crosscheck.get("skipped") and not crosscheck.get("matches_generator"):
        failures.append(
            {
                "check": "generator_crosscheck",
                "message": "Frozen prompt pack diverges from generator constants.",
                "rows": crosscheck["mismatches"],
            }
        )

    report = {
        "pack_path": str(pack_path),
        "pack_id": pack.get("pack_id"),
        "pack_version": pack.get("version"),
        "source_plan": pack.get("source_plan"),
        "tokenizer": tokenizer_name,
        "tokenizer_class": tokenizer.__class__.__name__,
        "add_special_tokens": False,
        "description_count_suffix": "\n\n",
        "levels": list(levels),
        "max_description_spread_allowed": max_description_spread,
        "description_token_spread": description_spread,
        "description_rows": description_rows,
        "container_rows": container_rows,
        "single_token_container_count": len(container_rows) - len(non_single_containers),
        "container_count": len(container_rows),
        "generator_crosscheck": crosscheck,
        "passes": not failures,
        "failures": failures,
    }
    return report


def _print_summary(report: dict[str, Any]) -> None:
    status = "PASS" if report["passes"] else "FAIL"
    print(f"{status} tokenizer audit for {report['tokenizer']}")
    print(
        "description counts with suffix: "
        + ", ".join(
            f"{row['level']}={row['frozen_token_count_with_suffix']}"
            for row in report["description_rows"]
        )
    )
    print(
        f"description spread: {report['description_token_spread']} "
        f"(allowed {report['max_description_spread_allowed']})"
    )
    print(
        "single-token containers: "
        f"{report['single_token_container_count']}/{report['container_count']}"
    )
    if not report["generator_crosscheck"].get("skipped"):
        print(
            "generator crosscheck: "
            + (
                "match"
                if report["generator_crosscheck"]["matches_generator"]
                else "mismatch"
            )
        )
    if report["failures"]:
        print("failures:")
        for failure in report["failures"]:
            print(f"- {failure['check']}: {failure['message']}")


def main() -> None:
    args = parse_args()
    pack_path = Path(args.pack)
    tokenizer = load_tokenizer(args.tokenizer, args.allow_tokenizer_download)
    levels = (
        tuple(part.strip() for part in args.levels.split(",") if part.strip())
        if args.levels
        else DEFAULT_LEVELS
    )
    report = build_report(
        pack_path=pack_path,
        tokenizer_name=args.tokenizer,
        tokenizer=tokenizer,
        max_description_spread=args.max_description_spread,
        skip_generator_crosscheck=args.skip_generator_crosscheck,
        levels=levels,
    )
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    _print_summary(report)
    if not report["passes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
