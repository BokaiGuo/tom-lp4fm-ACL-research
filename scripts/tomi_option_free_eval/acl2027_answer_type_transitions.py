"""Replay answer-type evaluations and count where room responses move."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from acl2027_p136_container import INSTRUCTIONS, make_rows
from acl2027_p137_hitom import DATA_SHA, classify, normalize
from analyze_followup import RESULTS, evaluation


def transitions(before, after, mask):
    counts = Counter((a, b) for a, b, keep in zip(before, after, mask, strict=True) if keep)
    return {left: {right: count for (source, right), count in sorted(counts.items())
                   if source == left}
            for left in sorted({source for source, _ in counts})}


def tomi_categories(records, stories, rows):
    categories = []
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        story = stories[index // 2]
        gold = "initial" if index % 2 == 0 and story["discordant"] else "current"
        label = evaluation.map_answer(record["text"], story["names"])
        rooms = re.findall(r"(?m)^\w+ (?:entered|exited) the (.+)\.$", row["prompt"])
        answer = re.sub(r"^the ", "", normalize(record["text"]).strip("."))
        if label is not None:
            categories.append("correct" if label == gold else "wrong_container")
        elif answer in {normalize(room) for room in rooms}:
            categories.append("story_room")
        else:
            categories.append("other_unmapped")
    return categories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hitom-data", required=True, type=Path)
    options = parser.parse_args()
    tomi = RESULTS / "p136_20261218"
    hitom = RESULTS / "p137_20261218"
    stories = evaluation.parse_stories(evaluation.get_archive())
    assert evaluation.digest(options.hitom_data) == DATA_SHA
    examples = json.loads(options.hitom_data.read_text())
    assert len(examples) == 1200
    report = {"claim_eligible": False, "analysis": "posthoc paired transitions",
              "tomi": {}, "hitom": {}}
    for model in ("base", "sft"):
        tomi_outcomes = {}
        for arm in INSTRUCTIONS:
            rows = make_rows(stories, arm)
            records, _ = evaluation.read_records(tomi, f"{model}_{arm}", rows)
            tomi_outcomes[arm] = tomi_categories(records, stories, rows)
        before, after = [tomi_outcomes[arm] for arm in ("format", "container")]
        report["tomi"][model] = {
            role: transitions(before, after,
                              [story["discordant"] and (role == "mover") == (index == 1)
                               for story in stories for index in range(2)])
            for role in ("nonmover", "mover")
        }
    evaluation.ARCHIVE_SHA = DATA_SHA
    for model in ("base", "sft"):
        hitom_outcomes = {}
        for arm, instruction in INSTRUCTIONS.items():
            rows = [dict(row_id=str(i),
                         prompt=f"{item['story'].strip().replace('_', ' ')}\nQuestion: "
                                f"{item['question'].replace('_', ' ')}\n{instruction}\nAnswer:")
                    for i, item in enumerate(examples)]
            records, _ = evaluation.read_records(hitom, f"{model}_{arm}", rows)
            hitom_outcomes[arm] = [
                "correct" if correct else "wrong_container" if known
                else "story_room" if room else "other_unmapped"
                for correct, known, room, _ in classify(records, examples)
            ]
        before, after = [hitom_outcomes[arm] for arm in ("format", "container")]
        report["hitom"][model] = transitions(
            before, after, [item["question_order"] == 1 for item in examples]
        )
    evaluation.write_json(tomi / "answer_type_transitions.json", report)


if __name__ == "__main__":
    main()
