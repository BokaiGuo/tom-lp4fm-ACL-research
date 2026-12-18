"""Audit reality substitutions and unmapped outputs on archived ToMi and Hi-ToM runs."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from acl2027_p136_container import INSTRUCTIONS, make_rows
from acl2027_p137_hitom import DATA_SHA, normalize
from analyze_followup import RESULTS, evaluation


def first_line(text):
    return next((line for line in text.splitlines() if line.strip()), "")


def matches(text, names):
    text = normalize(first_line(text))
    return {name for name in names
            if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text)}


def audit_hitom(examples, records):
    counts = {key: Counter() for key in ("all", "order_1")}
    for example, record in zip(examples, records, strict=True):
        options = {normalize(s) for s in re.findall(r"(?:^|, )\w+\. ([^,]+)", example["choices"])}
        story = example["story"]
        mentioned = {normalize(s) for s in re.findall(r"\b(?:is in|moved the [\w ]+ to) the (\w+)\.", story)}
        rooms = {normalize(s) for s in re.findall(r"\b(?:entered|exited) the ([\w ]+)\.", story)}
        gold = normalize(example["answer"])
        assert gold in options and gold in mentioned
        hits = matches(record["text"], options)
        line = first_line(record["text"])
        bare = re.sub(r"^the ", "", normalize(line).rstrip("."))
        if len(hits) > 1:
            category = "ambiguous_official_containers"
        elif hits:
            category = "correct" if gold in hits else "wrong_official_container"
        elif bare in rooms:
            category = "exact_story_room"
        elif matches(line, mentioned - options):
            category = "story_container_outside_official_options"
        elif re.fullmatch(r"\d+", bare):
            category = ("exact_story_line_number" if int(bare) in
                        {int(n) for n in re.findall(r"(?m)^(\d+) ", story)}
                        else "other_numeric")
        elif record["budget_exhausted"]:
            category = "budget_exhausted_without_mapping"
        elif not line:
            category = "no_nonempty_line"
        else:
            category = "other_unmapped"
        counts["all"][category] += 1
        if example["question_order"] == 1:
            counts["order_1"][category] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hitom-data", type=Path, required=True)
    args = parser.parse_args()
    assert evaluation.digest(args.hitom_data) == DATA_SHA
    examples = json.loads(args.hitom_data.read_text())
    root = RESULTS / "p136_20261218"
    stories = evaluation.parse_stories(evaluation.get_archive())
    format_rows = make_rows(stories, "format")
    container_rows = make_rows(stories, "container")
    before, before_source = evaluation.read_records(root, "sft_format", format_rows)
    after, after_source = evaluation.read_records(root, "sft_container", container_rows)
    transitions = Counter()
    for index, story in enumerate(stories):
        if not story["discordant"]:
            continue
        before_text = before[2 * index]["text"]
        rooms = {normalize(s) for s in re.findall(
            r"(?m)^\w+ (?:entered|exited) the (.+)\.$", format_rows[2 * index]["prompt"]
        )}
        if evaluation.map_answer(before_text, story["names"]) is not None:
            continue
        if re.sub(r"^the ", "", normalize(before_text).strip(".")) not in rooms:
            continue
        label = evaluation.map_answer(after[2 * index]["text"], story["names"])
        transitions[label or "unmapped"] += 1
    assert sum(transitions.values()) == 128

    evaluation.ARCHIVE_SHA = DATA_SHA
    hitom = {}
    for arm, instruction in INSTRUCTIONS.items():
        rows = [dict(row_id=str(i), prompt=f"{e['story'].strip().replace('_', ' ')}\nQuestion: "
                    f"{e['question'].replace('_', ' ')}\n{instruction}\nAnswer:")
                for i, e in enumerate(examples)]
        records, source = evaluation.read_records(RESULTS / "p137_20261218", f"sft_{arm}", rows)
        hitom[arm] = dict(counts=audit_hitom(examples, records), scores_sha256=source["scores_sha256"])
    evaluation.write_json(root / "answer_source_audit.json", dict(
        claim_eligible=False,
        posthoc=True,
        tomi=dict(discordant_nonmover_room_to=transitions,
                  format_scores_sha256=before_source["scores_sha256"],
                  container_scores_sha256=after_source["scores_sha256"]),
        hitom=hitom,
    ))


if __name__ == "__main__":
    main()
