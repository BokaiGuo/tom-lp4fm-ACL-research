"""Run and analyze the ToMi answer-type prompt diagnostic."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analyze_p133 import unmapped_story_rooms
from analyze_followup import RESULTS, compare, evaluation, paired

OUTPUT = RESULTS / "p136_20261218"
INSTRUCTIONS = {
    "format": "Reply with the name only.",
    "container": "Reply with the name of the container only.",
}


def make_rows(stories, arm):
    rows = []
    for story in stories:
        for row in story["inputs"]:
            prefix, marker, suffix = row["prompt"].rpartition("\nAnswer:")
            assert marker and not suffix
            rows.append(dict(row, prompt=f"{prefix}\n{INSTRUCTIONS[arm]}\nAnswer:"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--analyze-only", action="store_true")
    options = parser.parse_args()
    stories = evaluation.parse_stories(evaluation.get_archive())
    original = [row for story in stories for row in story["inputs"]]
    args = SimpleNamespace(source="auto", max_new_tokens=64, gpu_fraction=.75,
                           cpu_memory_gib=32)
    results = {}
    for model, path, reference, label in (
        ("base", options.base, RESULTS / "p135_20261218", "olmo"),
        ("sft", options.sft, RESULTS / "p133_20261218", "olmo_sft"),
    ):
        archived, old_source = evaluation.read_records(reference, label, original)
        outputs = {}
        diagnostics = {}
        for arm in INSTRUCTIONS:
            rows = make_rows(stories, arm)
            name = f"{model}_{arm}"
            if not options.analyze_only:
                evaluation.generate(name, path, "local", options.output, rows, args)
            records, source = evaluation.read_records(options.output, name, rows)
            for key in ("files", "target_count", "gpus", "versions", "precision",
                        "max_new_tokens", "eos_ids", "chunk_size", "gpu_fraction",
                        "cpu_memory_gib"):
                assert old_source["identity"][key] == source["identity"][key], key
            room_flags = np.array([
                unmapped_story_rooms([story], rows[index:index + 2],
                                     records[index:index + 2])["explicit_story_room"] / 2
                for index, story in zip(range(0, len(rows), 2), stories, strict=True)
            ])
            outputs[arm] = (records, room_flags)
            diagnostics[arm] = dict(
                against_original=compare(stories, archived, records, 13618),
                unmapped_diagnostic=unmapped_story_rooms(stories, rows, records),
                score_sha256=source["scores_sha256"],
            )
        format_records, format_rooms = outputs["format"]
        typed_records, typed_rooms = outputs["container"]
        discordant = np.array([story["discordant"] for story in stories])
        draws = np.random.default_rng(13618).integers(404, size=(10000, 404))
        results[model] = dict(
            arms=diagnostics,
            container_minus_format=compare(stories, format_records, typed_records, 13618),
            room_rate_discordant=paired(format_rooms[discordant], typed_rooms[discordant],
                                        draws),
        )
    evaluation.write_json(options.output / "answer_type_comparison.json",
                          dict(claim_eligible=False, models=results))


if __name__ == "__main__":
    main()
