#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707/second_text_anchor_preflight")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _int(row: dict[str, str], key: str) -> int:
    try:
        return int(float(row.get(key, "0") or 0))
    except ValueError:
        return 0


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "0") or 0)
    except ValueError:
        return 0.0


def _rank_row(row: dict[str, str]) -> dict[str, Any]:
    model = row["model"]
    model_type = row.get("model_type", "")
    expected = _int(row, "n_weight_files_expected")
    present = _int(row, "n_weight_files_present")
    missing = max(expected - present, 0)
    size = _float(row, "model_size_b_from_name")
    text = _int(row, "is_text_only")
    high = _int(row, "is_high_capacity")
    reference = _int(row, "is_reference_model")
    config = _int(row, "local_config_ok")
    complete = _int(row, "weights_complete")

    if reference:
        priority = 99
        role = "reference_excluded"
        claim_value = "not a second anchor"
        run_risk = "already used as reference"
    elif complete and text and high:
        priority = 0
        role = "ready_anchor"
        claim_value = "runnable clean second text-only high-capacity anchor"
        run_risk = "ready"
    elif model == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
        priority = 1
        role = "primary_second_anchor"
        claim_value = "best clean anchor: text-only Qwen2 causal LM, 7B, non-reference checkpoint family"
        run_risk = "one missing large shard; active hf-mirror curl download"
    elif model == "Qwen/Qwen2.5-7B":
        priority = 2
        role = "fallback_same_family_base_anchor"
        claim_value = "tests whether the positive is instruction-checkpoint-specific within Qwen2.5-7B"
        run_risk = "full 4-shard download required; claim weaker than DeepSeek because same base family"
    elif model in {"Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"}:
        priority = 3
        role = "fallback_next_generation_qwen_anchor"
        claim_value = "tests a larger next-generation Qwen text model"
        run_risk = "use Transformers device_map=auto plus 8bit/4bit or CPU offload; Ollama generation is not enough because Stage-33 needs hooks"
    elif model.startswith("mistralai/Mistral-7B"):
        priority = 4
        role = "cross_architecture_boundary_anchor"
        claim_value = "useful as a cross-architecture boundary, but not a Qwen-family capacity anchor"
        run_risk = "tokenizer/architecture shift; write as boundary only"
    elif not text or not high or not config:
        priority = 90
        role = "not_clean_anchor"
        claim_value = "not suitable for the main second-anchor gate"
        run_risk = "not text-only, too small, or unreadable cache"
    else:
        priority = 50
        role = "unranked_candidate"
        claim_value = "candidate requires manual review"
        run_risk = "unknown"

    return {
        "priority": priority,
        "model": model,
        "role": role,
        "status": row.get("status", ""),
        "model_type": model_type,
        "architecture": row.get("architectures", ""),
        "size_b": size,
        "expected_weight_files": expected,
        "present_weight_files": present,
        "missing_weight_files_count": missing,
        "claim_value": claim_value,
        "run_risk": run_risk,
        "next_action": (
            "run Stage-33 after preflight"
            if priority == 0
            else "finish active download"
            if priority == 1
            else "download only if primary anchor fails or an additional anchor is needed"
            if priority in {2, 3, 4}
            else "do not use for the clean second-anchor claim"
        ),
    }


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Second Text-Only Anchor Candidate Rank",
        "",
        "This ranks models for the next oral-relevant Stage-33 anchor. The target is a clean text-only >=7B non-reference model that can run the unchanged answer-simplex gate.",
        "",
        "| priority | model | role | status | missing | claim value | run risk |",
        "| ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {priority} | `{model}` | {role} | `{status}` | {missing_weight_files_count} | {claim_value} | {run_risk} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Execution Policy",
            "",
            "Run DeepSeek first because it is the strongest clean Qwen-architecture text anchor and only one shard is missing. Keep Qwen2.5-7B base as the next fallback. For Qwen3-8B, use the Transformers/Accelerate offload path (`DEVICE_MAP=auto`, optional `LOAD_IN_8BIT=1` or `LOAD_IN_4BIT=1`) rather than Ollama, because the intervention runner needs hidden-state hooks and layer modules. Do not start heavy fallback downloads in parallel unless the primary download stalls, because parallel large downloads can slow the active shard and delay the first decisive Stage-33 result.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    rows = [_rank_row(row) for row in _read_csv(BASE_DIR / "second_text_anchor_candidates.csv")]
    rows = sorted(rows, key=lambda row: (row["priority"], row["model"]))
    _write_csv(BASE_DIR / "second_text_anchor_candidate_rank.csv", rows)
    (BASE_DIR / "second_text_anchor_candidate_rank.md").write_text(
        _markdown(rows), encoding="utf-8"
    )
    print(f"wrote second text anchor candidate rank to {BASE_DIR}")


if __name__ == "__main__":
    main()
