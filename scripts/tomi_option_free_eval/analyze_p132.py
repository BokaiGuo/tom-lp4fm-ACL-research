"""Paired P131/P132 comparison for answer coverage and token-budget effects."""

import hashlib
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

P131 = ROOT / "results/acl2027/p131_20261218"
P132 = ROOT / "results/acl2027/p132_20261218"
OUT = P132 / "analysis.json"
STOP_MANIFEST = json.loads((P131 / "line_stop_ids.json").read_text())
STOP_IDS = {
    model: set(info["eos_ids"] + info["newline_ending_token_ids"])
    for model, info in STOP_MANIFEST["models"].items()
}


def read_rows(folder, model, stories):
    progress = json.loads((folder / model / "progress.json").read_text())
    rows = [json.loads(line) for line in (folder / model / "scores.jsonl").read_text().splitlines()]
    assert len(rows) == len(stories) * 2
    assert len({row["row_id"] for row in rows}) == len(rows)
    assert [row["row_id"] for story in stories for row in story["inputs"]] == [
        row["row_id"] for row in rows
    ]
    chunk_bytes = b"".join(
        (folder / model / "chunks" / chunk["file"]).read_bytes()
        for chunk in progress["chunks"]
    )
    assert chunk_bytes == (folder / model / "scores.jsonl").read_bytes()
    return rows, progress


def classify(stories, rows, model):
    labels = np.array([
        evaluation.map_answer(row["text"], story["names"]) or "unknown"
        for story, pair in zip(stories, zip(rows[::2], rows[1::2], strict=True), strict=True)
        for row in pair
    ]).reshape(-1, 2)
    discordant = np.array([story["discordant"] for story in stories])
    gold = np.stack([np.where(discordant, "initial", "current"),
                     np.full(len(stories), "current")], axis=1)
    known = labels != "unknown"
    correct = labels == gold
    budget = np.array([
        not any(token in STOP_IDS[model] for token in row["ids"])
        for row in rows
    ], dtype=bool).reshape(-1, 2)
    return labels, known, correct, budget


def paired_summary(old, new, mask, seed=13218):
    indices = np.flatnonzero(mask)
    draws = np.random.default_rng(seed).integers(len(indices), size=(10000, len(indices)))
    result = {"stories": int(len(indices)), "metrics": {}}
    metrics = {
        "question_accuracy": (old[2][indices].mean(1), new[2][indices].mean(1)),
        "both_people_correct": (old[2][indices].all(1).astype(float),
                                new[2][indices].all(1).astype(float)),
        "mapped_question_coverage": (old[1][indices].mean(1), new[1][indices].mean(1)),
        "story_with_both_mapped": (old[1][indices].all(1).astype(float),
                                    new[1][indices].all(1).astype(float)),
    }
    for name, (before, after) in metrics.items():
        delta = after - before
        interval = np.quantile(delta[draws].mean(1), [0.025, 0.975])
        result["metrics"][name] = dict(
            p131=float(before.mean()), p132=float(after.mean()),
            change_pp=float(delta.mean() * 100),
            ci95_pp=(interval * 100).tolist(),
        )
    result["budget_exhaustion_questions"] = dict(
        p131=int(old[3][indices].sum()), p132=int(new[3][indices].sum())
    )
    result["response_transitions"] = {
        "correct_to_correct": int((old[2][indices] & new[2][indices]).sum()),
        "correct_to_wrong": int((old[2][indices] & ~new[2][indices]).sum()),
        "wrong_to_correct": int((~old[2][indices] & new[2][indices]).sum()),
        "wrong_to_wrong": int((~old[2][indices] & ~new[2][indices]).sum()),
        "unknown_to_mapped": int((~old[1][indices] & new[1][indices]).sum()),
        "mapped_to_unknown": int((old[1][indices] & ~new[1][indices]).sum()),
    }
    return result


def main():
    stories = evaluation.parse_stories(evaluation.get_archive())
    outputs = {}
    result = dict(status="exploratory", claim_eligible=False,
                  archive_sha256=evaluation.ARCHIVE_SHA, strata={}, models={},
                  p131_to_p132={})
    provenance = {}
    for model in ("qwen", "olmo"):
        old_rows, old_progress = read_rows(P131, model, stories)
        new_rows, new_progress = read_rows(P132, model, stories)
        old_identity, new_identity = old_progress["identity"], new_progress["identity"]
        assert old_identity["inputs"] == new_identity["inputs"]
        assert old_identity["revision"] == new_identity["revision"]
        assert new_identity["max_new_tokens"] == 32
        assert new_identity["precision"] == "bfloat16"
        old = classify(stories, old_rows, model)
        new = classify(stories, new_rows, model)
        outputs[model] = new_rows
        model_summary = evaluation.analyze(
            stories, {model: new_rows}, {model: {
                "p131_revision": old_identity["revision"],
                "p132_revision": new_identity["revision"],
                "p131_scores_sha256": hashlib.sha256((P131 / model / "scores.jsonl").read_bytes()).hexdigest(),
                "p132_scores_sha256": hashlib.sha256((P132 / model / "scores.jsonl").read_bytes()).hexdigest(),
            }}
        )["strata"]
        mask_by_stratum = {
            "discordant": np.array([s["discordant"] for s in stories]),
            "concordant": np.array([not s["discordant"] for s in stories]),
            "all": np.ones(len(stories), dtype=bool),
        }
        for stratum, mask in mask_by_stratum.items():
            model_summary[stratum]["models"][model]["budget_exhausted_questions"] = int(
                new[3][mask].sum()
            )
        result["models"][model] = model_summary
        result["p131_to_p132"][model] = {
            name: paired_summary(old, new, mask) for name, mask in mask_by_stratum.items()
        }
        provenance[model] = dict(
            p131_code_sha256=old_identity["code"],
            p132_code_sha256=new_identity["code"],
            p131_design_sha256=old_identity["design"],
            p132_design_sha256=new_identity["design"],
            checkpoint_revision=new_identity["revision"],
            p132_completed_rows=new_progress["identity"]["target_count"],
        )
    compare = {}
    for stratum in ("discordant", "concordant", "all"):
        compare[stratum] = {}
        for phase, source in (("p131", P131), ("p132", P132)):
            values = {}
            for model in ("qwen", "olmo"):
                rows, _ = read_rows(source, model, stories)
                scores = classify(stories, rows, model)
                mask = mask_by_stratum[stratum]
                values[model] = scores[2][mask].all(1)
            gap = values["qwen"].astype(float) - values["olmo"].astype(float)
            count = int(mask_by_stratum[stratum].sum())
            draws = np.random.default_rng(13218).integers(count, size=(10000, count))
            ci = np.quantile(gap[draws].mean(1), [0.025, 0.975])
            compare[stratum][phase] = dict(
                qwen=float(values["qwen"].mean()), olmo=float(values["olmo"].mean()),
                qwen_minus_olmo_pp=float(gap.mean() * 100), ci95_pp=(ci * 100).tolist(),
            )
    result["pairwise_model_comparison"] = compare
    result["provenance"] = provenance
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"pairwise_model_comparison": compare,
                      "p131_to_p132": result["p131_to_p132"]}, indent=2))


if __name__ == "__main__":
    main()
