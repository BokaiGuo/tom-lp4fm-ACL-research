"""Compare archived ToMi answer-line replay and matched OLMo checkpoints."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if (HERE / "run.py").is_file():
    ROOT = HERE.parents[1]
else:
    ROOT = HERE.parent
    sys.path.insert(0, str(ROOT / "research/tomi_option_free"))
import run as evaluation

RESULTS = ROOT / "results/acl2027"


def paired(old, new, draws):
    delta = new.astype(float) - old
    low, high = np.quantile(delta[draws].mean(1), [.025, .975])
    return dict(old=float(old.mean()), new=float(new.mean()),
                difference_pp=float(delta.mean() * 100),
                ci95_pp=[float(low * 100), float(high * 100)])


def classify(stories, records):
    return np.array([
        [evaluation.map_answer(record["text"], story["names"]) or "unknown"
         for record in pair]
        for story, pair in zip(stories, zip(records[::2], records[1::2], strict=True),
                               strict=True)
    ])


def compare(stories, earlier, later, seed):
    discordant = np.array([story["discordant"] for story in stories])
    gold = np.stack([np.where(discordant, "initial", "current"),
                     np.full(len(stories), "current")], axis=1)
    before, after = (classify(stories, records) for records in (earlier, later))
    results = {}
    for name, mask in (("discordant", discordant), ("concordant", ~discordant),
                       ("all", np.ones(len(stories), dtype=bool))):
        count = int(mask.sum())
        draws = np.random.default_rng(seed).integers(count, size=(10000, count))
        old, new = before[mask], after[mask]
        old_hit, new_hit = old == gold[mask], new == gold[mask]
        results[name] = dict(
            stories=count, changed_answer_labels=int((old != new).sum()),
            old_same_location=int(((old[:, 0] == old[:, 1]) & (old[:, 0] != "unknown")).sum()),
            new_same_location=int(((new[:, 0] == new[:, 1]) & (new[:, 0] != "unknown")).sum()),
            coverage=paired((old != "unknown").mean(1), (new != "unknown").mean(1), draws),
            nonmover_accuracy=paired(old_hit[:, 0], new_hit[:, 0], draws),
            mover_accuracy=paired(old_hit[:, 1], new_hit[:, 1], draws),
            both_correct=paired(old_hit.all(1), new_hit.all(1), draws),
        )
    return results


def main():
    stories = evaluation.parse_stories(evaluation.get_archive())
    rows = [row for story in stories for row in story["inputs"]]
    p134 = RESULTS / "p134_20261218"
    stop_manifest = json.loads((RESULTS / "p131_20261218/line_stop_ids.json").read_text())
    report = dict(claim_eligible=False, line_stop={})
    replay = {}
    for model in ("qwen", "olmo"):
        old, old_source = evaluation.read_records(RESULTS / "p132_20261218", model, rows)
        new, new_source = evaluation.read_records(p134, model, rows)
        assert old_source["identity"]["max_new_tokens"] == new_source["identity"]["max_new_tokens"] == 32
        stop = stop_manifest["models"][model]
        stop_ids = set(stop["eos_ids"] + stop["newline_ending_token_ids"])
        assert set(new_source["identity"]["eos_ids"]) == stop_ids
        previous_lengths = [
            next((index + 1 for index, token in enumerate(row["ids"]) if token in stop_ids),
                 len(row["ids"]))
            for row in old
        ]
        replay[model] = new
        report["line_stop"][model] = dict(
            strata=compare(stories, old, new, 13218),
            old_first_line_budget_exhausted=sum(
                not any(token in stop_ids for token in row["ids"]) for row in old
            ),
            new_first_line_budget_exhausted=sum(row["budget_exhausted"] for row in new),
            exact_token_prefix_matches=sum(
                left["ids"][:length] == right["ids"]
                for left, right, length in zip(old, new, previous_lengths, strict=True)
            ),
            old_total_generated_tokens=sum(len(row["ids"]) for row in old),
            new_total_generated_tokens=sum(len(row["ids"]) for row in new),
            old_source=old_source["scores_sha256"], new_source=new_source["scores_sha256"],
        )
    report["line_stop_model_comparison"] = compare(stories, replay["olmo"], replay["qwen"], 13118)
    evaluation.write_json(p134 / "paired_replay.json", report)
    p133 = RESULTS / "p133_20261218"
    if (p133 / "olmo_sft/scores.jsonl").is_file():
        sft, source = evaluation.read_records(p133, "olmo_sft", rows)
        assert source["identity"]["max_new_tokens"] == 32
        assert source["identity"]["files"]["pytorch_model.bin"] == (
            "338aeb8b3049cc9b19ba1f3e6df4b5280f3e002b5ae9e38328a353d8f072d534"
        )
        evaluation.write_json(p133 / "base_vs_sft.json", dict(
            claim_eligible=False, paired=compare(stories, replay["olmo"], sft, 13318),
            base_source=report["line_stop"]["olmo"]["new_source"],
            sft_source=source["scores_sha256"],
            base_budget_exhausted=sum(row["budget_exhausted"] for row in replay["olmo"]),
            sft_budget_exhausted=sum(row["budget_exhausted"] for row in sft),
        ))


if __name__ == "__main__":
    main()
