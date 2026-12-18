"""Compare the 64-token run against the archived 32-token answer lines."""

import json
from pathlib import Path
from analyze_followup import RESULTS, compare, evaluation

OUTPUT = RESULTS / "p135_20261218"


def main():
    stories = evaluation.parse_stories(evaluation.get_archive())
    rows = [row for story in stories for row in story["inputs"]]
    later_records = {}
    by_model = {}
    for model in ("qwen", "olmo"):
        earlier, old_source = evaluation.read_records(
            RESULTS / "p132_20261218", model, rows
        )
        later, new_source = evaluation.read_records(OUTPUT, model, rows)
        assert old_source["identity"]["max_new_tokens"] == 32
        assert new_source["identity"]["max_new_tokens"] == 64
        stop_ids = set(new_source["identity"]["eos_ids"])
        old_stop = [
            next((i + 1 for i, token in enumerate(record["ids"]) if token in stop_ids),
                 None)
            for record in earlier
        ]
        later_records[model] = later
        by_model[model] = dict(
            earlier_unfinished=sum(stop is None for stop in old_stop),
            later_unfinished=sum(record["budget_exhausted"] for record in later),
            earlier_row_count=len(earlier),
            later_row_count=len(later),
            exact_answer_token_prefix_matches=sum(
                old["ids"][:stop] == new["ids"]
                for old, new, stop in zip(earlier, later, old_stop, strict=True)
                if stop is not None
            ),
            strata=compare(stories, earlier, later, 13518),
            earlier_source=old_source["scores_sha256"],
            later_source=new_source["scores_sha256"],
        )
    evaluation.write_json(OUTPUT / "budget_comparison.json", dict(
        claim_eligible=False,
        comparator="P132 first-line scoring, EOS-only generation vs P135 line-stop generation",
        by_model=by_model,
        qwen_minus_olmo=compare(stories, later_records["olmo"], later_records["qwen"], 13518),
    ))


if __name__ == "__main__":
    main()
