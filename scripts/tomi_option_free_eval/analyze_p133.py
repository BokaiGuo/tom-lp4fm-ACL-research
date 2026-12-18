"""Score the matched OLMo base and SFT checkpoints under the 64-token protocol."""

import re

from analyze_followup import RESULTS, compare, evaluation


def unmapped_story_rooms(stories, rows, records):
    def normalize(text):
        return " ".join(text.casefold().replace("_", " ").split())

    counts = dict(unmapped=0, explicit_story_room=0)
    for index, (row, record) in enumerate(zip(rows, records, strict=True)):
        if evaluation.map_answer(record["text"], stories[index // 2]["names"]) is not None:
            continue
        counts["unmapped"] += 1
        rooms = re.findall(r"(?m)^\w+ (?:entered|exited) the (.+)\.$", row["prompt"])
        answer = re.sub(r"^the ", "", normalize(record["text"]).strip("."))
        counts["explicit_story_room"] += answer in {normalize(room) for room in rooms}
    return counts


def main():
    stories = evaluation.parse_stories(evaluation.get_archive())
    rows = [row for story in stories for row in story["inputs"]]
    output = RESULTS / "p133_20261218"
    base, base_source = evaluation.read_records(RESULTS / "p135_20261218", "olmo", rows)
    sft, sft_source = evaluation.read_records(output, "olmo_sft", rows)
    a, b = (source["identity"] for source in (base_source, sft_source))
    for key in ("input_sha256", "archive", "precision", "code", "versions",
                "target_count", "chunk_size", "gpu_fraction", "cpu_memory_gib"):
        assert a[key] == b[key], key
    assert a["max_new_tokens"] == b["max_new_tokens"] == 64
    assert b["files"]["pytorch_model.bin"] == (
        "338aeb8b3049cc9b19ba1f3e6df4b5280f3e002b5ae9e38328a353d8f072d534"
    )
    evaluation.write_json(output / "base_vs_sft.json", dict(
        claim_eligible=False,
        primary="discordant nonmover accuracy, SFT minus Base",
        strata=compare(stories, base, sft, 13318),
        posthoc_unmapped_diagnostic=dict(
            base=unmapped_story_rooms(stories, rows, base),
            sft=unmapped_story_rooms(stories, rows, sft),
        ),
        budget_exhausted={model: sum(r["budget_exhausted"] for r in records)
                          for model, records in (("base", base), ("sft", sft))},
        score_sha256=dict(base=base_source["scores_sha256"],
                          sft=sft_source["scores_sha256"]),
    ))


if __name__ == "__main__":
    main()
