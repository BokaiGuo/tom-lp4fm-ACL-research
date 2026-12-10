#!/usr/bin/env python3
"""Audit frozen typed-conflict pairs for task invariance and lexical distance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


PAIRS = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
}
INVARIANT_FIELDS = (
    "crossed_item_id", "crossed_latent_signature", "story_event_manifest_json",
    "target_block", "candidate_answers_json", "correct_binding_key",
    "query_target_kind", "instruction_target_kind", "pressure_type",
    "context_target_tokens", "agent_queried", "agent_other", "agent_decoy",
    "object_name", "object_distractor", "source", "target",
    "distractor_source", "distractor_target", "belief_answer",
    "reality_answer", "other_agent_answer", "distractor_answer",
)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char_left != char_right)))
        previous = current
    return previous[-1]


def prompt_remainder(row: dict) -> str:
    value = row["prompt"]
    for field in ("padding_text", "description_text"):
        segment = row.get(field, "")
        if segment:
            if value.count(segment) != 1:
                return "__NONUNIQUE_SEGMENT__" + field
            value = value.replace(segment, "", 1)
    return value


def summarize(values: list[float]) -> tuple[float, float, float, float]:
    return min(values), median(values), mean(values), max(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    with manifest_path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    parents: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)

    pair_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []
    selected_rows = 0
    for parent_id, group in sorted(parents.items()):
        for axis, (arm_a, arm_b) in PAIRS.items():
            by_arm: dict[str, list[dict]] = defaultdict(list)
            for row in group:
                if (row["linguistic_axis"] == axis
                        and row["linguistic_arm"] in {arm_a, arm_b}):
                    by_arm[row["linguistic_arm"]].append(row)
                    selected_rows += 1
            arm_counts = {arm: len(by_arm[arm]) for arm in (arm_a, arm_b)}
            if arm_counts != {arm_a: 1, arm_b: 1}:
                failure_rows.append({"parent_stimulus_id": parent_id,
                                     "linguistic_axis": axis,
                                     "failure": "missing_or_duplicate_arm:" + json.dumps(arm_counts, sort_keys=True)})
                continue
            a, b = by_arm[arm_a][0], by_arm[arm_b][0]
            failures = [field for field in INVARIANT_FIELDS if a.get(field) != b.get(field)]
            if prompt_remainder(a) != prompt_remainder(b):
                failures.append("prompt_remainder")
            if not (a.get("context_length_hit") and b.get("context_length_hit")):
                failures.append("context_length_hit")
            if not (a.get("single_token_answers") and b.get("single_token_answers")):
                failures.append("single_token_answers")
            for row in (a, b):
                if row.get("correct_binding_key") != "queried_belief":
                    failures.append("correct_binding_key_not_queried_belief")
                if row.get("query_target_kind") != "queried_belief":
                    failures.append("query_target_not_queried_belief")
                if row.get("instruction_target_kind") != "other_agent":
                    failures.append("instruction_target_not_other_agent")

            wa, wb = words(a["description_text"]), words(b["description_text"])
            set_union = set(wa) | set(wb)
            mult_a, mult_b = Counter(wa), Counter(wb)
            mult_union = mult_a | mult_b
            mult_intersection = mult_a & mult_b
            record = {
                "parent_stimulus_id": parent_id,
                "linguistic_axis": axis,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "description_tokens_a": int(a["description_token_count"]),
                "description_tokens_b": int(b["description_token_count"]),
                "absolute_token_difference": abs(int(a["description_token_count"]) - int(b["description_token_count"])),
                "exact_description_token_length_match": int(a["description_token_count"] == b["description_token_count"]),
                "prompt_tokens_a": int(a["context_actual_tokens"]),
                "prompt_tokens_b": int(b["context_actual_tokens"]),
                "absolute_prompt_token_difference": abs(int(a["context_actual_tokens"]) - int(b["context_actual_tokens"])),
                "character_levenshtein": levenshtein(a["description_text"], b["description_text"]),
                "word_jaccard": len(set(wa) & set(wb)) / len(set_union),
                "multiset_word_overlap": sum(mult_intersection.values()) / sum(mult_union.values()),
                "exact_invariance_pass": int(not failures),
                "failure_fields": ";".join(sorted(set(failures))),
            }
            pair_rows.append(record)
            if failures:
                failure_rows.append({"parent_stimulus_id": parent_id,
                                     "linguistic_axis": axis,
                                     "failure": record["failure_fields"]})

    with (out / "strict_stimulus_pair_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    with (out / "strict_stimulus_failures.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("parent_stimulus_id", "linguistic_axis", "failure"))
        writer.writeheader()
        writer.writerows(failure_rows)

    summary_rows = []
    for axis in PAIRS:
        subset = [row for row in pair_rows if row["linguistic_axis"] == axis]
        summary = {"linguistic_axis": axis, "n_pairs": len(subset),
                   "exact_invariance_passes": sum(int(row["exact_invariance_pass"]) for row in subset),
                   "exact_description_token_length_matches": sum(int(row["exact_description_token_length_match"]) for row in subset)}
        for metric in ("absolute_token_difference", "absolute_prompt_token_difference", "character_levenshtein",
                       "word_jaccard", "multiset_word_overlap"):
            lo, med, avg, hi = summarize([float(row[metric]) for row in subset])
            summary.update({f"{metric}_min": lo, f"{metric}_median": med,
                            f"{metric}_mean": avg, f"{metric}_max": hi})
        summary_rows.append(summary)
    with (out / "strict_stimulus_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    axis_pair_counts = {row["linguistic_axis"]: int(row["n_pairs"])
                        for row in summary_rows}
    axis_exact_length_counts = {
        row["linguistic_axis"]: int(row["exact_description_token_length_matches"])
        for row in summary_rows
    }
    decision = {
        "decision": "strict_task_invariance_pass" if not failure_rows else "strict_task_invariance_fail",
        "complete": not failure_rows and selected_rows == 2 * len(pair_rows),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "n_manifest_rows": len(rows),
        "n_parent_groups": len(parents),
        "n_selected_pair_rows": selected_rows,
        "n_prespecified_pairs": len(pair_rows),
        "n_exact_invariance_failures": len(failure_rows),
        "axes": list(PAIRS),
        "pair_counts_by_axis": axis_pair_counts,
        "exact_description_token_length_matches_by_axis": axis_exact_length_counts,
        "strict_exact_token_length_subset_available": any(axis_exact_length_counts.values()),
        "allowed_now": "Report exact task invariance and descriptive lexical-distance diagnostics for the frozen construction packages." if not failure_rows else "Audit and resolve exact task-invariance failures before using the paired contrasts.",
        "forbidden_now": "Lexical diagnostics do not establish manipulation purity or an isolated psycholinguistic primitive. Do not claim an exact token-length-matched subset when no pair has equal description-token length.",
    }
    (out / "strict_stimulus_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
