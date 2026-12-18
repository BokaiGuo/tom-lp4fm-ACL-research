"""Compare numbered and unnumbered prompts for all Hi-ToM order-1 questions."""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acl2027_p136_container import INSTRUCTIONS
from acl2027_p137_hitom import DATA_SHA, classify
from analyze_followup import RESULTS, evaluation, paired


def rows_for(examples, strip_numbers=False):
    rows = []
    for index, item in examples:
        story = item["story"].strip().replace("_", " ")
        if strip_numbers:
            story = re.sub(r"(?m)^\d+ ", "", story)
        question = item["question"].replace("_", " ")
        rows.append(dict(row_id=str(index), prompt=(
            f"{story}\nQuestion: {question}\n{INSTRUCTIONS['container']}\nAnswer:"
        )))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--output", type=Path, default=RESULTS / "p138_20261218")
    parser.add_argument("--analyze-only", action="store_true")
    options = parser.parse_args()
    assert evaluation.digest(options.data) == DATA_SHA
    evaluation.ARCHIVE_SHA = DATA_SHA
    all_examples = list(enumerate(json.loads(options.data.read_text())))
    indexed = [(i, e) for i, e in all_examples if e["question_order"] == 1]
    examples = [e for _, e in indexed]
    assert len(examples) == len({e["story"] for e in examples}) == 240
    options.output.mkdir(parents=True, exist_ok=True)
    archive = RESULTS / "p137_20261218"
    previous, old_source = evaluation.read_records(archive, "sft_container", rows_for(all_examples))
    args = SimpleNamespace(source="auto", max_new_tokens=64, gpu_fraction=.75,
                           cpu_memory_gib=32)
    outputs, sources = {}, {}
    for arm, strip_numbers in (("numbered", False), ("unnumbered", True)):
        rows = rows_for(indexed, strip_numbers)
        if not options.analyze_only:
            evaluation.generate(arm, options.sft, "local", options.output, rows, args)
        records, source = evaluation.read_records(options.output, arm, rows)
        for key in ("files", "precision", "max_new_tokens", "chunk_size", "eos_ids"):
            assert source["identity"][key] == old_source["identity"][key], key
        outputs[arm] = records
        sources[arm] = source["scores_sha256"]
    before, after = (outputs[name] for name in ("numbered", "unnumbered"))
    classification = [classify(records, examples) for records in (before, after)]
    draws = np.random.default_rng(13718).integers(240, size=(10000, 240))

    def numeric(records):
        return np.array([bool(re.fullmatch(r"\d+\.?", r["text"].strip())) for r in records])

    metrics = {name: paired(left, right, draws) for name, left, right in (
        ("accuracy", classification[0][:, 0], classification[1][:, 0]),
        ("coverage", classification[0][:, 1], classification[1][:, 1]),
        ("numeric_answer", numeric(before), numeric(after)),
    )}
    evaluation.write_json(options.output / "numbering_comparison.json", dict(
        claim_eligible=False, questions=len(examples), unnumbered_minus_numbered=metrics,
        raw_numbered_answer_matches_archive=sum(
            r["text"] == previous[i]["text"] for r, (i, _) in zip(before, indexed, strict=True)),
        source_sha256=DATA_SHA, score_sha256=sources,
    ))


if __name__ == "__main__":
    main()
