#!/usr/bin/env python3
"""Freeze FANToM first-order belief and per-character source labels.

The manifest preserves the official labels verbatim, while also exposing a
normalized binary view used by the scorer.  It deliberately does not invent
additional belief-answer types: FANToM supplies exactly one correct and one
wrong answer for each first-order BeliefQ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


OFFICIAL_ARCHIVE_SHA256 = (
    "1d08dfa0ea474c7f83b9bc7e3a7b466eab25194043489dd618b4c5223e1253a4"
)
ROTATIONS = (
    {"rotation_id": "correct_is_A", "correct_label": "A", "wrong_label": "B"},
    {"rotation_id": "correct_is_B", "correct_label": "B", "wrong_label": "A"},
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_binary_label(value: str) -> str:
    if value == "yes":
        return "yes"
    if value in {"no", "no:long"}:
        return "no"
    raise ValueError(f"unsupported FANToM binary label: {value!r}")


def target_person(question: str) -> str:
    match = re.match(r"^Does (.+?) know (?:this information|the precise correct answer)", question)
    if not match:
        raise ValueError(f"cannot recover target person from: {question!r}")
    return match.group(1)


def normalize_list_person(value: str) -> str:
    return value.removeprefix("and ").strip()


def binary_records(qas: list[dict[str, Any]]) -> list[dict[str, str]]:
    records = []
    for qa in qas:
        raw = qa["correct_answer"]
        records.append(
            {
                "person": target_person(qa["question"]),
                "question": qa["question"],
                "label_raw": raw,
                "label": normalize_binary_label(raw),
                "missed_info_accessibility": qa["missed_info_accessibility"],
            }
        )
    return records


def list_binary_discrepancy(
    list_qa: dict[str, Any], binary: list[dict[str, str]]
) -> dict[str, list[str]] | None:
    listed_yes = {normalize_list_person(value) for value in list_qa["correct_answer"]}
    listed_no = {normalize_list_person(value) for value in list_qa["wrong_answer"]}
    binary_yes = {row["person"] for row in binary if row["label"] == "yes"}
    binary_no = {row["person"] for row in binary if row["label"] == "no"}
    if listed_yes == binary_yes and listed_no == binary_no:
        return None
    return {
        "list_yes": sorted(listed_yes),
        "binary_yes": sorted(binary_yes),
        "list_no": sorted(listed_no),
        "binary_no": sorted(binary_no),
    }


def build_manifest(source: list[dict[str, Any]], dataset_hash: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    first_order_states: Counter[str] = Counter()
    list_mismatch_sets: list[str] = []
    answerability_mismatch_sets: list[str] = []

    for source_row in source:
        first_order = [qa for qa in source_row["beliefQAs"] if qa["tom_type"] == "first-order"]
        if len(first_order) != 1:
            raise ValueError(f"{source_row['set_id']}: expected one first-order BeliefQ")
        belief = first_order[0]
        state = belief["missed_info_accessibility"]
        if state not in {"accessible", "inaccessible"}:
            raise ValueError(f"{source_row['set_id']}: invalid first-order state {state!r}")
        first_order_states[state] += 1

        info = binary_records(source_row["infoAccessibilityQAs_binary"])
        answerability = binary_records(source_row["answerabilityQAs_binary"])
        info_people = {row["person"] for row in info}
        answerability_people = {row["person"] for row in answerability}
        if len(info_people) != len(info) or len(answerability_people) != len(answerability):
            raise ValueError(f"{source_row['set_id']}: duplicate per-person binary question")
        if info_people != answerability_people:
            raise ValueError(f"{source_row['set_id']}: accessibility/answerability people differ")

        info_list_mismatch = list_binary_discrepancy(
            source_row["infoAccessibilityQA_list"], info
        )
        answer_list_mismatch = list_binary_discrepancy(
            source_row["answerabilityQA_list"], answerability
        )
        if info_list_mismatch or answer_list_mismatch:
            list_mismatch_sets.append(source_row["set_id"])

        info_by_person = {row["person"]: row["label"] for row in info}
        answer_by_person = {row["person"]: row["label"] for row in answerability}
        if info_by_person != answer_by_person:
            answerability_mismatch_sets.append(source_row["set_id"])

        manifest.append(
            {
                "set_id": source_row["set_id"],
                "part_id": source_row["part_id"],
                "conv_id": source_row["conv_id"],
                "dataset_sha256": dataset_hash,
                "official_archive_sha256": OFFICIAL_ARCHIVE_SHA256,
                "short_context": source_row["short_context"],
                "full_context": source_row["full_context"],
                "missed_info": source_row["missed_info"],
                "joining_speaker": source_row["joining_speaker"],
                "first_order_accessibility": state,
                "belief": {
                    "question": belief["question"],
                    "correct_answer": belief["correct_answer"],
                    "wrong_answer": belief["wrong_answer"],
                    "question_type": belief["question_type"],
                    "tom_type": belief["tom_type"],
                },
                "fact": source_row["factQA"],
                "info_accessibility": info,
                "answerability": answerability,
                "label_rotations": list(ROTATIONS),
                "source_annotation_flags": {
                    "list_binary_discrepancy": info_list_mismatch,
                    "answerability_list_binary_discrepancy": answer_list_mismatch,
                    "accessibility_answerability_binary_discrepancy": (
                        info_by_person != answer_by_person
                    ),
                },
            }
        )

    set_ids = [row["set_id"] for row in manifest]
    conv_ids = {row["conv_id"] for row in manifest}
    structure_valid = (
        len(manifest) == 870
        and len(set(set_ids)) == 870
        and first_order_states == Counter({"inaccessible": 642, "accessible": 228})
        and all(
            {entry["label"] for entry in row["info_accessibility"]}.issubset({"yes", "no"})
            and {entry["label"] for entry in row["answerability"]}.issubset({"yes", "no"})
            and len(row["label_rotations"]) == 2
            for row in manifest
        )
    )
    audit = {
        "decision": (
            "fantom_source_consistency_manifest_ready"
            if structure_valid
            else "fantom_source_consistency_manifest_invalid"
        ),
        "complete": structure_valid,
        "n_sets": len(manifest),
        "n_unique_sets": len(set(set_ids)),
        "n_conversations": len(conv_ids),
        "first_order_counts": dict(sorted(first_order_states.items())),
        "n_info_binary_questions": sum(len(row["info_accessibility"]) for row in manifest),
        "n_answerability_binary_questions": sum(len(row["answerability"]) for row in manifest),
        "n_list_binary_discrepancy_sets": len(set(list_mismatch_sets)),
        "list_binary_discrepancy_sets": sorted(set(list_mismatch_sets)),
        "n_accessibility_answerability_discrepancy_sets": len(
            set(answerability_mismatch_sets)
        ),
        "accessibility_answerability_discrepancy_sets": sorted(
            set(answerability_mismatch_sets)
        ),
        "dataset_sha256": dataset_hash,
        "official_archive_sha256": OFFICIAL_ARCHIVE_SHA256,
        "independent_sampling_unit": "conv_id",
        "primary_label_surface": "per-person binary info-accessibility labels",
        "allowed_now": "Run frozen A/B-rotation scoring and preserve source anomalies.",
        "forbidden_now": (
            "Manifest validation is not model evidence; list labels must not silently "
            "override contradictory per-person binary labels."
        ),
    }
    return manifest, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="external/fantom-main/data/fantom/fantom_v1.json",
    )
    parser.add_argument(
        "--output",
        default="runs/coling2027_fantom_source_consistency_20261006/manifest.jsonl",
    )
    parser.add_argument(
        "--audit",
        default="runs/coling2027_fantom_source_consistency_20261006/manifest_audit.json",
    )
    args = parser.parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    audit_path = Path(args.audit)
    source = json.loads(input_path.read_text(encoding="utf-8"))
    manifest, audit = build_manifest(source, sha256(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    audit["manifest_sha256"] = sha256(output_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))
    if not audit["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
