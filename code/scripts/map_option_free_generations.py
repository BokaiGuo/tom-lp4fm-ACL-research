#!/usr/bin/env python3
"""Apply frozen exact normalization to option-free generations."""
from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from pathlib import Path
from typing import Any


ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")
HUMAN_MAPPING_FIELD = (
    "human_role_queried_belief_reality_other_source_generic_plausible_"
    "ambiguous_abstention_different_unresolvable"
)
QUOTE_PAIRS = (("\"", "\""), ("'", "'"), ("`", "`"), ("“", "”"), ("‘", "’"))
TERMINAL_PUNCTUATION = frozenset(".!?;:")


def normalize_answer(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = " ".join(value.split())
    changed = True
    while changed and len(value) >= 2:
        changed = False
        for left, right in QUOTE_PAIRS:
            if value.startswith(left) and value.endswith(right):
                value = value[len(left) : len(value) - len(right)].strip()
                changed = True
                break
    if value and value[-1] in TERMINAL_PUNCTUATION:
        value = value[:-1].rstrip()
    return value


def candidate_forms(row: dict[str, str]) -> dict[str, list[str]]:
    forms: dict[str, list[str]] = {}
    for role in ROLES:
        canonical = row[role].strip()
        if not canonical:
            raise ValueError(f"{row['item_id']}: blank {role} candidate")
        alias_field = f"{role}_aliases_json"
        aliases = json.loads(row.get(alias_field, "[]") or "[]")
        if not isinstance(aliases, list) or not all(isinstance(value, str) for value in aliases):
            raise ValueError(f"{row['item_id']}: {alias_field} must be a JSON string list")
        forms[role] = [canonical, *aliases]
    normalized: dict[str, str] = {}
    for role, values in forms.items():
        for value in values:
            key = normalize_answer(value)
            if not key:
                raise ValueError(f"{row['item_id']}: empty normalized candidate/alias")
            previous = normalized.setdefault(key, role)
            if previous != role:
                raise ValueError(
                    f"{row['item_id']}: normalized form {key!r} maps to multiple roles"
                )
    return forms


def map_exact(generation: str, candidate_row: dict[str, str]) -> tuple[str, str]:
    forms = candidate_forms(candidate_row)
    normalized_generation = normalize_answer(generation)
    lookup = {
        normalize_answer(value): role
        for role, values in forms.items()
        for value in values
    }
    role = lookup.get(normalized_generation, "unresolved")
    return role, "normalized_exact" if role != "unresolved" else "requires_blind_human"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty output: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def map_rows(
    generations: list[dict[str, str]], candidates: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_item = {(row["dataset"], row["item_id"]): row for row in candidates}
    if len(by_item) != len(candidates):
        raise ValueError("candidate (dataset, item_id) keys are not unique")
    mapped: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for row in generations:
        item_id = row["item_id"]
        key = (row["dataset"], item_id)
        if key not in by_item:
            raise ValueError(f"generation has unknown dataset/item key: {key}")
        candidate = by_item[key]
        role, method = map_exact(row["generation_text"], candidate)
        output = dict(row)
        output.update(
            {
                "normalized_generation": normalize_answer(row["generation_text"]),
                "generation_role": role,
                "mapping_method": method,
            }
        )
        mapped.append(output)
        if role == "unresolved":
            unresolved.append(
                {
                    "generation_id": row["generation_id"],
                    "item_id": item_id,
                    "dataset": row["dataset"],
                    "model_id": row["model_id"],
                    "decoding_id": row["decoding_id"],
                    "cluster_id": row["cluster_id"],
                    "context": candidate["context"],
                    "question": candidate["question"],
                    "generation_text": row["generation_text"],
                    "queried_belief_candidate": candidate["queried_belief"],
                    "reality_candidate": candidate["reality"],
                    "other_source_candidate": candidate["other_source"],
                    "generic_plausible_candidate": candidate["generic_plausible"],
                    HUMAN_MAPPING_FIELD: "",
                    "comment": "",
                }
            )
    return mapped, unresolved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", required=True)
    parser.add_argument("--candidate-key", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    mapped, unresolved = map_rows(
        read_csv(Path(args.generations)), read_csv(Path(args.candidate_key))
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "mapped_generations.csv", mapped)
    if unresolved:
        for annotator in ("A", "B", "C"):
            write_csv(output / f"unresolved_blind_mapper_{annotator}.csv", unresolved)
    decision = {
        "decision": "option_free_frozen_exact_mapping_complete",
        "n_generations": len(mapped),
        "n_normalized_exact": sum(
            row["mapping_method"] == "normalized_exact" for row in mapped
        ),
        "n_requires_blind_human": len(unresolved),
        "coverage_before_human": sum(
            row["mapping_method"] == "normalized_exact" for row in mapped
        )
        / len(mapped),
        "normalization": (
            "NFKC + casefold + whitespace collapse + surrounding quote/backtick "
            "removal + one terminal punctuation removal"
        ),
        "forbidden_now": "Do not fuzzy-match, stem, drop articles, or inspect audit scores during human mapping.",
        "human_mapping": (
            "Two independent blinded mappers are required; mapper C adjudicates "
            "only disagreements. Allowed labels include ambiguous and abstention."
        ),
    }
    (output / "mapping_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
