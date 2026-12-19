"""Attribute the Hi-ToM numbering comparison to paired answer transitions."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from acl2027_answer_source_audit import first_line
from acl2027_p137_hitom import DATA_SHA, classify
from acl2027_p138_hitom_numbering import rows_for
from analyze_followup import RESULTS, evaluation


def answer_category(record, score, story):
    correct, mapped, room, exhausted = score
    if mapped:
        return "correct" if correct else "wrong_container"
    line = first_line(record["text"]).strip()
    numeric = re.fullmatch(r"(\d+)\.?", line)
    if numeric:
        numbers = {int(n) for n in re.findall(r"(?m)^(\d+) ", story)}
        return "story_line_number" if int(numeric[1]) in numbers else "other_number"
    if room:
        return "story_room"
    if exhausted:
        return "unmapped_budget_exhausted"
    return "other_unmapped"


def summarize(examples, before, after):
    pairs = list(zip(examples, before, after, strict=True))
    reports = {}
    for order in ("all", 0, 1, 2, 3, 4):
        transitions = Counter(
            (old, new) for item, old, new in pairs
            if order == "all" or item["question_order"] == order
        )
        n = sum(transitions.values())
        by_initial_category = {}
        for (old, new), count in sorted(transitions.items()):
            row = by_initial_category.setdefault(old, {})
            row[new] = count
        net = {
            old: counts.get("correct", 0) - (sum(counts.values()) if old == "correct" else 0)
            for old, counts in by_initial_category.items()
        }
        reports[str(order)] = {
            "questions": n,
            "correct_numbered": sum(by_initial_category.get("correct", {}).values()),
            "correct_unnumbered": sum(count for (old, new), count in transitions.items() if new == "correct"),
            "transitions": by_initial_category,
            "net_correct_delta_by_initial_category": net,
            "net_correct_delta": sum(net.values()),
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if evaluation.digest(args.data) != DATA_SHA:
        raise ValueError("Unexpected official Hi-ToM archive")
    evaluation.ARCHIVE_SHA = DATA_SHA
    examples = json.loads(args.data.read_text())
    indexed = list(enumerate(examples))
    old_root = RESULTS / "p137_20261218"
    new_root = RESULTS / "p139_20261218"
    expected = json.loads((new_root / "checkpoint_numbering.json").read_text())
    result = dict(claim_eligible=False, evidence="exploratory_posthoc",
                  dataset_sha256=DATA_SHA, score_sha256={}, models={}, interaction={})
    for model in ("base", "sft"):
        outcomes = []
        for arm, root, label in (("numbered", old_root, f"{model}_container"),
                                 ("unnumbered", new_root, f"{model}_unnumbered")):
            rows = rows_for(indexed, strip_numbers=arm == "unnumbered")
            records, source = evaluation.read_records(root, label, rows)
            key = f"{model}_{arm}"
            if source["scores_sha256"] != expected["score_sha256"][key]:
                raise ValueError(f"Archived output differs from the original comparison: {key}")
            result["score_sha256"][key] = source["scores_sha256"]
            outcomes.append([
                answer_category(record, score, item["story"])
                for record, score, item in zip(records, classify(records, examples), examples, strict=True)
            ])
        result["models"][model] = summarize(examples, *outcomes)
    for order, reference in expected["strata"].items():
        counts = reference["metrics"]["accuracy"]["counts"]
        base, sft = (result["models"][model][order] for model in ("base", "sft"))
        for model, report in (("base", base), ("sft", sft)):
            for arm in ("numbered", "unnumbered"):
                if counts[f"{model}_{arm}"] != report[f"correct_{arm}"]:
                    raise ValueError(f"Correctness differs from the original comparison: {model}/{arm}/{order}")
        numeric = sum(sft["net_correct_delta_by_initial_category"].get(category, 0)
                      for category in ("story_line_number", "other_number"))
        total = sft["net_correct_delta"] - base["net_correct_delta"]
        result["interaction"][order] = {
            "checkpoint_gap_change_in_correct_answers": total,
            "sft_numeric_to_correct": numeric,
            "all_other_net_transitions": total - numeric,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluation.write_json(args.output, result)


if __name__ == "__main__":
    main()
