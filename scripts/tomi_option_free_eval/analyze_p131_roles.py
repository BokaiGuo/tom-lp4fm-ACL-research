"""Audit P131 free-generation accuracy by queried ToMi character role."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = next((path for path in (
    HERE,
    HERE / "tomi_option_free",
    HERE.parent / "research/tomi_option_free",
    HERE.parent.parent / "research/tomi_option_free",
) if (path / "run.py").is_file()))
REPO = next(parent for parent in HERE.parents if (parent / "results").is_dir())
sys.path.insert(0, str(PACKAGE))
import run as evaluation

RESULTS = REPO / "results/acl2027/p131_20261218"
OUTPUT = RESULTS / "role_analysis.json"
STOP_MANIFEST = RESULTS / "line_stop_ids.json"
MODELS = ("qwen", "olmo")


def main():
    stories = evaluation.parse_stories(evaluation.get_archive())
    stop_manifest = json.loads(STOP_MANIFEST.read_text())
    masks = {
        "discordant": np.array([story["discordant"] for story in stories]),
        "concordant": np.array([not story["discordant"] for story in stories]),
        "all": np.ones(len(stories), dtype=bool),
    }
    output = dict(status="exploratory", claim_eligible=False,
                  role_order=["nonmover", "mover"], strata={}, provenance={})
    predictions = {}
    for model in MODELS:
        folder = RESULTS / model
        rows = [json.loads(line) for line in (folder / "scores.jsonl").read_text().splitlines()]
        progress = json.loads((folder / "progress.json").read_text())
        stop_info = stop_manifest["models"][model]
        stop_ids = set(stop_info["eos_ids"] + stop_info["newline_ending_token_ids"])
        assert len(rows) == 1998
        labels = np.array([
            evaluation.map_answer(row["text"], story["names"]) or "unknown"
            for story, pair in zip(stories, zip(rows[::2], rows[1::2], strict=True), strict=True)
            for row in pair
        ]).reshape(-1, 2)
        discordant = masks["discordant"]
        gold = np.stack((np.where(discordant, "initial", "current"),
                          np.full(len(stories), "current")), axis=1)
        predictions[model] = dict(
            labels=labels, known=labels != "unknown", correct=labels == gold,
            budget=np.array([
                not any(token in stop_ids for token in row["ids"])
                for row in rows
            ], dtype=bool).reshape(-1, 2),
        )
        output["provenance"][model] = dict(
            revision=progress["identity"]["revision"],
            input_sha256=progress["identity"]["inputs"],
            output_sha256=hashlib.sha256((folder / "scores.jsonl").read_bytes()).hexdigest(),
            stop_ids_sha256=stop_info["stop_ids_sha256"],
        )

    for stratum, mask in masks.items():
        n = int(mask.sum())
        draws = np.random.default_rng(13118).integers(n, size=(10000, n))
        output["strata"][stratum] = dict(stories=n, models={}, qwen_minus_olmo={})
        for model in MODELS:
            run = predictions[model]
            correct = run["correct"][mask]
            known = run["known"][mask]
            exhausted = run["budget"][mask]
            role_results = {}
            for role_index, role in enumerate(("nonmover", "mover")):
                values = correct[:, role_index].astype(float)
                interval = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
                role_results[role] = dict(
                    correct=int(values.sum()), total=n,
                    accuracy=float(values.mean()), ci95=interval.tolist(),
                    coverage=float(known[:, role_index].mean()),
                    budget_exhausted=int(exhausted[:, role_index].sum()),
                )
            output["strata"][stratum]["models"][model] = dict(
                per_role=role_results,
                both_correct=int(correct.all(axis=1).sum()),
                same_answer_both=int((known.all(axis=1) &
                                      (run["labels"][mask, 0] == run["labels"][mask, 1])).sum()),
            )
        diff = predictions["qwen"]["correct"][mask].astype(float) - predictions["olmo"]["correct"][mask].astype(float)
        for role_index, role in enumerate(("nonmover", "mover")):
            values = diff[:, role_index]
            interval = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
            output["strata"][stratum]["qwen_minus_olmo"][role] = dict(
                gap_pp=float(values.mean() * 100),
                ci95_pp=(interval * 100).tolist(),
            )
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["strata"]["discordant"], indent=2))


if __name__ == "__main__":
    main()
