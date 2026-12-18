"""Run the answer-type diagnostic on a locally supplied official Hi-ToM archive."""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acl2027_p136_container import INSTRUCTIONS
from analyze_followup import RESULTS, evaluation

DATA_SHA = "e64492527ac15119b4a60aacb2803a615b3fbc13bc37bbbceba6e339f42f3810"


def normalize(text):
    return " ".join(text.casefold().replace("_", " ").split())


def classify(records, examples):
    outcomes = []
    for record, example in zip(records, examples, strict=True):
        choices = {
            normalize(choice): normalize(choice)
            for choice in re.findall(r"(?:^|, )\w+\. ([^,]+)", example["choices"])
        }
        gold = normalize(example["answer"])
        assert gold in choices
        mapped = evaluation.map_answer(record["text"], choices)
        rooms = {
            normalize(room)
            for room in re.findall(r"(?m)\b(?:entered|exited) the ([\w ]+)\.", example["story"])
        }
        first = next((line for line in record["text"].splitlines() if line.strip()), "")
        room_answer = re.sub(r"^the ", "", normalize(first).strip("."))
        outcomes.append([mapped == gold, mapped is not None,
                         mapped is None and room_answer in rooms, record["budget_exhausted"]])
    return np.array(outcomes, dtype=float)


def summarize(examples, before, after):
    orders = np.array([example["question_order"] for example in examples])
    names = ("accuracy", "coverage", "exact_story_room_error", "budget_exhaustion")
    report = {}
    for order in ("all", 0, 1, 2, 3, 4):
        mask = orders == order if order != "all" else np.ones(len(examples), dtype=bool)
        stories = [item["story"] for item, keep in zip(examples, mask, strict=True) if keep]
        _, group = np.unique(stories, return_inverse=True)
        counts = np.bincount(group)
        draws = np.random.default_rng(13718).integers(len(counts), size=(10000, len(counts)))
        result = dict(questions=int(mask.sum()), stories=len(counts), metrics={})
        for index, name in enumerate(names):
            a, b = before[mask, index], after[mask, index]
            delta = b - a
            sums = np.bincount(group, weights=delta)
            interval = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [.025, .975])
            result["metrics"][name] = dict(format=float(a.mean()), container=float(b.mean()),
                                           difference_pp=float(100 * delta.mean()),
                                           ci95_pp=(100 * interval).tolist())
        report[str(order)] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--output", type=Path, default=RESULTS / "p137_20261218")
    parser.add_argument("--analyze-only", action="store_true")
    options = parser.parse_args()
    assert evaluation.digest(options.data) == DATA_SHA
    examples = json.loads(options.data.read_text())
    assert len(examples) == 1200
    assert len({(item["story"], item["question"]) for item in examples}) == 1200
    args = SimpleNamespace(source="auto", max_new_tokens=64, gpu_fraction=.75,
                           cpu_memory_gib=32)
    # The shared writer uses this digest in generation and replay identities.
    evaluation.ARCHIVE_SHA = DATA_SHA
    report = dict(claim_eligible=False, source_sha256=DATA_SHA, checkpoints={})
    for model, path in (("base", options.base), ("sft", options.sft)):
        predictions = {}
        provenance = {}
        for arm, instruction in INSTRUCTIONS.items():
            rows = []
            for index, item in enumerate(examples):
                story = item["story"].strip().replace("_", " ")
                question = item["question"].replace("_", " ")
                rows.append(dict(row_id=str(index),
                                 prompt=f"{story}\nQuestion: {question}\n{instruction}\nAnswer:"))
            name = f"{model}_{arm}"
            if not options.analyze_only:
                evaluation.generate(name, path, "local", options.output, rows, args)
            records, source = evaluation.read_records(options.output, name, rows)
            predictions[arm] = classify(records, examples)
            provenance[arm] = source["scores_sha256"]
        report["checkpoints"][model] = dict(
            strata=summarize(examples, predictions["format"], predictions["container"]),
            score_sha256=provenance,
        )
    evaluation.write_json(options.output / "answer_type_transfer.json", report)


if __name__ == "__main__":
    main()
