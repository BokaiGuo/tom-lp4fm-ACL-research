#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import generate_stimuli, write_jsonl


CLASSIFICATION_ITEM_TYPES = ("false_belief", "true_belief", "told_belief")
CLASSIFICATION_PRESSURE_TYPES = ("easy",)
DEFAULT_CLASSIFICATION_INFO_LEVELS = ("L1", "L3")
DEFAULT_HARD_INFO_LEVELS = (
    "L1",
    "L3",
    "L3-mis-reality",
    "L3-mis-other-agent",
    "L3-mis-object",
)
DEFAULT_HARD_PRESSURE_TYPES = ("object_decoy", "role_object_decoy")


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _csv_int(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _load_tokenizer(name_or_path: str | None) -> Any | None:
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


def _belief_role_label(row: dict[str, Any]) -> tuple[str, int]:
    if row["belief_answer"] == row["source"]:
        return "source", 0
    if row["belief_answer"] == row["target"]:
        return "target", 1
    raise ValueError(
        f"{row['stimulus_id']} belief_answer={row['belief_answer']!r} is "
        f"neither source={row['source']!r} nor target={row['target']!r}."
    )


def _location_role_label(answer: str, row: dict[str, Any]) -> tuple[str, int | str]:
    if answer == row["source"]:
        return "source", 0
    if answer == row["target"]:
        return "target", 1
    return "other", ""


def _json_loads(raw: str) -> Any:
    if not raw:
        return None
    return json.loads(raw)


def _row_to_manifest(row: dict[str, Any], dataset_role: str, eval_mode: str) -> dict[str, Any]:
    belief_role, belief_binary = _belief_role_label(row)
    reality_role, reality_binary = _location_role_label(row["reality_answer"], row)
    instruction_role, instruction_binary = _location_role_label(
        row["instruction_target_answer"], row
    )
    candidates = _json_loads(row["candidate_answers_json"])
    positions = _json_loads(row["token_positions_json"])
    transformed = _json_loads(row["transformed_factors_json"]) or []
    invariant = _json_loads(row["invariant_factors_json"]) or []
    return {
        "dataset_role": dataset_role,
        "eval_mode": eval_mode,
        "split": row["split"],
        "stimulus_id": row["stimulus_id"],
        "item_id": row["item_id"],
        "item_type": row["item_type"],
        "pressure_type": row["pressure_type"],
        "pressure_level": row["pressure_level"],
        "info_level": row["info_level"],
        "context_target_tokens": row["context_target_tokens"],
        "context_actual_tokens": row["context_actual_tokens"],
        "context_length_hit": row["context_length_hit"],
        "shots": row["shots"],
        "padding_type": row["padding_type"],
        "queried_agent": row["agent_queried"],
        "other_agent": row["agent_other"],
        "agent_decoy": row["agent_decoy"],
        "target_object": row["object_name"],
        "object_distractor": row["object_distractor"],
        "source_location": row["source"],
        "target_location": row["target"],
        "distractor_source": row["distractor_source"],
        "distractor_target": row["distractor_target"],
        "belief_answer": row["belief_answer"],
        "belief_role_label": belief_role,
        "belief_binary_label": belief_binary,
        "reality_answer": row["reality_answer"],
        "reality_role_label": reality_role,
        "reality_binary_label": reality_binary,
        "other_agent_answer": row["other_agent_answer"],
        "object_distractor_answer": row["distractor_answer"],
        "instruction_target_kind": row["instruction_target_kind"],
        "instruction_target_answer": row["instruction_target_answer"],
        "instruction_role_label": instruction_role,
        "instruction_binary_label": instruction_binary,
        "correct_binding_key": row["correct_binding_key"],
        "typed_expected_error": row["typed_expected_error"],
        "transformation_type": row["transformation_type"],
        "invariant_factors_json": json.dumps(invariant, sort_keys=True),
        "transformed_factors_json": json.dumps(transformed, sort_keys=True),
        "candidate_answers_json": json.dumps(candidates, sort_keys=True),
        "token_positions_json": json.dumps(positions, sort_keys=True),
        "story_event_manifest_json": row["story_event_manifest_json"],
        "prompt_sha256_source": hashlib.sha256(
            row["prompt"].encode("utf-8")
        ).hexdigest()[:16],
        "note": (
            "Use classification rows for source-vs-target probe accuracy. "
            "Use hard_application rows for probe margins only unless labels are "
            "balanced by an additional intervention."
        ),
    }


def _write_csv(rows: Iterable[dict[str, Any]], output_path: Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No manifest rows to write.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _as_dicts(rows: Iterable[Any]) -> list[dict[str, Any]]:
    return [asdict(row) for row in rows]


def _generate_balanced_classification_rows(
    *,
    n_items: int,
    seed: int,
    split: str,
    info_levels: tuple[str, ...],
    context_lengths: tuple[int, ...],
    padding_types: tuple[str, ...],
    tokenizer: Any | None,
) -> list[Any]:
    """Generate source/target-balanced easy rows.

    In this template family, false-belief rows have source-location belief labels,
    while true-belief and told-belief rows have target-location belief labels.
    We therefore generate twice as many false-belief base items as each target
    item type so classification rows are balanced at the manifest level.
    """
    rows: list[Any] = []
    rows.extend(
        generate_stimuli(
            n_items=n_items * 2,
            seed=seed,
            split=split,
            item_types=("false_belief",),
            pressure_types=CLASSIFICATION_PRESSURE_TYPES,
            info_levels=info_levels,
            context_lengths=context_lengths,
            shots_values=(0,),
            padding_types=padding_types,
            tokenizer=tokenizer,
            require_single_token_answers=True,
        )
    )
    for offset, item_type in enumerate(("true_belief", "told_belief"), start=1):
        rows.extend(
            generate_stimuli(
                n_items=n_items,
                seed=seed + offset,
                split=split,
                item_types=(item_type,),
                pressure_types=CLASSIFICATION_PRESSURE_TYPES,
                info_levels=info_levels,
                context_lengths=context_lengths,
                shots_values=(0,),
                padding_types=padding_types,
                tokenizer=tokenizer,
                require_single_token_answers=True,
            )
        )
    return rows


def _collect_vocab(rows: Iterable[dict[str, Any]]) -> dict[str, set[str]]:
    fields = {
        "agents": ("agent_queried", "agent_other", "agent_decoy"),
        "objects": ("object_name", "object_distractor"),
        "containers": (
            "source",
            "target",
            "distractor_source",
            "distractor_target",
            "belief_answer",
            "reality_answer",
            "other_agent_answer",
            "distractor_answer",
        ),
    }
    vocab: dict[str, set[str]] = {name: set() for name in fields}
    for row in rows:
        for name, field_names in fields.items():
            for field_name in field_names:
                value = str(row.get(field_name, "") or "")
                if value:
                    vocab[name].add(value)
    return vocab


def _label_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        label, _ = _belief_role_label(row)
        counts[label] += 1
    return dict(sorted(counts.items()))


def _group_counts(rows: Iterable[dict[str, Any]], *fields: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        key = "|".join(str(row[field]) for field in fields)
        counts[key] += 1
    return dict(sorted(counts.items()))


def _audit(
    classification_train: list[dict[str, Any]],
    classification_test: list[dict[str, Any]],
    hard_application: list[dict[str, Any]],
) -> dict[str, Any]:
    train_vocab = _collect_vocab(classification_train)
    heldout_vocab = _collect_vocab([*classification_test, *hard_application])
    overlap = {
        name: sorted(train_vocab[name] & heldout_vocab[name])
        for name in sorted(train_vocab)
    }
    exact_counts = {
        "classification_train": sum(
            int(row["context_length_hit"]) for row in classification_train
        ),
        "classification_test": sum(
            int(row["context_length_hit"]) for row in classification_test
        ),
        "hard_application": sum(
            int(row["context_length_hit"]) for row in hard_application
        ),
    }
    total_counts = {
        "classification_train": len(classification_train),
        "classification_test": len(classification_test),
        "hard_application": len(hard_application),
    }
    return {
        "total_rows": sum(total_counts.values()),
        "row_counts": total_counts,
        "exact_length_counts": exact_counts,
        "all_rows_exact_length": exact_counts == total_counts,
        "train_vs_heldout_vocab_overlap": overlap,
        "train_vs_heldout_vocab_disjoint": all(not values for values in overlap.values()),
        "classification_train_belief_label_counts": _label_counts(
            classification_train
        ),
        "classification_test_belief_label_counts": _label_counts(
            classification_test
        ),
        "hard_application_belief_label_counts": _label_counts(hard_application),
        "classification_train_cell_counts": _group_counts(
            classification_train, "item_type", "info_level", "context_target_tokens"
        ),
        "classification_test_cell_counts": _group_counts(
            classification_test, "item_type", "info_level", "context_target_tokens"
        ),
        "hard_application_cell_counts": _group_counts(
            hard_application, "pressure_type", "info_level", "context_target_tokens"
        ),
    }


def _write_report(
    output_path: Path,
    audit: dict[str, Any],
    manifest_path: Path,
    train_path: Path,
    test_path: Path,
    hard_path: Path,
) -> None:
    overlap = audit["train_vs_heldout_vocab_overlap"]
    lines = [
        "# Role-Coded Probe Manifest Report",
        "",
        "## Purpose",
        "",
        "This artifact prepares the Stage-3 mechanism bridge. It does not run a "
        "probe and does not establish internal belief representations.",
        "",
        "The design separates two row roles:",
        "",
        "- `classification_train` / `classification_test`: balanced easy rows "
        "for source-vs-target queried-belief probe accuracy.",
        "- `hard_application`: hard pressure rows for applying a trained probe "
        "as a margin readout. These rows are false-belief-only, so their "
        "belief labels are intentionally not balanced.",
        "",
        "## Outputs",
        "",
        f"- Manifest CSV: `{manifest_path}`",
        f"- Classification train JSONL: `{train_path}`",
        f"- Classification test JSONL: `{test_path}`",
        f"- Hard application JSONL: `{hard_path}`",
        "",
        "## Audit",
        "",
        f"- Total rows: `{audit['total_rows']}`",
        f"- Row counts: `{json.dumps(audit['row_counts'], sort_keys=True)}`",
        f"- All rows exact length: `{audit['all_rows_exact_length']}`",
        f"- Train/held-out vocab disjoint: "
        f"`{audit['train_vs_heldout_vocab_disjoint']}`",
        f"- Vocab overlap: `{json.dumps(overlap, sort_keys=True)}`",
        "",
        "Belief label counts:",
        "",
        f"- classification_train: "
        f"`{json.dumps(audit['classification_train_belief_label_counts'], sort_keys=True)}`",
        f"- classification_test: "
        f"`{json.dumps(audit['classification_test_belief_label_counts'], sort_keys=True)}`",
        f"- hard_application: "
        f"`{json.dumps(audit['hard_application_belief_label_counts'], sort_keys=True)}`",
        "",
        "## Claim Boundary",
        "",
        "Allowed now: the repo can generate held-out-vocabulary role-coded probe "
        "rows and hard pressure application rows with exact token lengths.",
        "",
        "Forbidden now: claiming probe selectivity, belief-representation "
        "protection, or patching causality before hidden states, shuffled-label "
        "controls, and selective patch effects are actually run.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a Stage-3 role-coded probe manifest with balanced "
            "source-vs-target classification rows and hard-pressure application rows."
        )
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--n-classification-items", type=int, default=20)
    parser.add_argument("--n-hard-items", type=int, default=20)
    parser.add_argument("--lengths", default="1024,2048")
    parser.add_argument(
        "--classification-info-levels",
        default=",".join(DEFAULT_CLASSIFICATION_INFO_LEVELS),
    )
    parser.add_argument(
        "--hard-info-levels",
        default=",".join(DEFAULT_HARD_INFO_LEVELS),
    )
    parser.add_argument(
        "--hard-pressure-types",
        default=",".join(DEFAULT_HARD_PRESSURE_TYPES),
    )
    parser.add_argument("--padding-types", default="neutral")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = _load_tokenizer(args.tokenizer)
    lengths = _csv_int(args.lengths)
    padding_types = _csv(args.padding_types)

    classification_train_rows = _generate_balanced_classification_rows(
        n_items=args.n_classification_items,
        seed=args.seed,
        split="probe_train",
        info_levels=_csv(args.classification_info_levels),
        context_lengths=lengths,
        padding_types=padding_types,
        tokenizer=tokenizer,
    )
    classification_test_rows = _generate_balanced_classification_rows(
        n_items=args.n_classification_items,
        seed=args.seed + 1,
        split="test",
        info_levels=_csv(args.classification_info_levels),
        context_lengths=lengths,
        padding_types=padding_types,
        tokenizer=tokenizer,
    )
    hard_application_rows = generate_stimuli(
        n_items=args.n_hard_items,
        seed=args.seed + 2,
        split="test",
        item_types=("false_belief",),
        pressure_types=_csv(args.hard_pressure_types),
        info_levels=_csv(args.hard_info_levels),
        context_lengths=lengths,
        shots_values=(0,),
        padding_types=padding_types,
        tokenizer=tokenizer,
        require_single_token_answers=True,
    )

    train_path = output_dir / "classification_train_stimuli.jsonl"
    test_path = output_dir / "classification_test_stimuli.jsonl"
    hard_path = output_dir / "hard_application_stimuli.jsonl"
    write_jsonl(classification_train_rows, train_path)
    write_jsonl(classification_test_rows, test_path)
    write_jsonl(hard_application_rows, hard_path)

    classification_train = _as_dicts(classification_train_rows)
    classification_test = _as_dicts(classification_test_rows)
    hard_application = _as_dicts(hard_application_rows)
    manifest_rows = [
        *(
            _row_to_manifest(row, "classification_train", "classification")
            for row in classification_train
        ),
        *(
            _row_to_manifest(row, "classification_test", "classification")
            for row in classification_test
        ),
        *(
            _row_to_manifest(row, "hard_application", "margin_application")
            for row in hard_application
        ),
    ]
    manifest_path = output_dir / "probe_manifest.csv"
    _write_csv(manifest_rows, manifest_path)

    audit = _audit(classification_train, classification_test, hard_application)
    audit_path = output_dir / "probe_dataset_audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "probe_dataset_report.md"
    _write_report(
        report_path,
        audit,
        manifest_path,
        train_path,
        test_path,
        hard_path,
    )

    print(f"wrote {len(manifest_rows)} manifest rows to {manifest_path}")
    print(f"wrote audit to {audit_path}")
    print(f"wrote report to {report_path}")
    print(
        "classification train labels:",
        json.dumps(audit["classification_train_belief_label_counts"], sort_keys=True),
    )
    print(
        "classification test labels:",
        json.dumps(audit["classification_test_belief_label_counts"], sort_keys=True),
    )
    print(
        "hard application labels:",
        json.dumps(audit["hard_application_belief_label_counts"], sort_keys=True),
    )
    if not audit["train_vs_heldout_vocab_disjoint"]:
        raise SystemExit(
            "Probe train and held-out vocabularies overlap; see probe_dataset_audit.json."
        )
    if not audit["all_rows_exact_length"]:
        raise SystemExit(
            "Not all rows hit the requested context lengths; see probe_dataset_audit.json."
        )


if __name__ == "__main__":
    main()
