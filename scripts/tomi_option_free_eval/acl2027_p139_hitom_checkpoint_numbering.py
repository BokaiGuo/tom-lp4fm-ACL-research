"""Evaluate both OLMo checkpoints with and without story line numbers."""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acl2027_p137_hitom import DATA_SHA, classify
from acl2027_p138_hitom_numbering import rows_for
from analyze_followup import RESULTS, evaluation


def summarize(examples, predictions):
    orders = np.array([item["question_order"] for item in examples])
    report = {}
    for order in ("all", 0, 1, 2, 3, 4):
        mask = orders == order if order != "all" else np.ones(len(examples), dtype=bool)
        stories = [item["story"] for item, keep in zip(examples, mask, strict=True) if keep]
        _, cluster = np.unique(stories, return_inverse=True)
        sizes = np.bincount(cluster)
        draws = np.random.default_rng(13918).integers(len(sizes), size=(10000, len(sizes)))
        denominators = sizes[draws].sum(axis=1)

        def estimate(values):
            totals = np.bincount(cluster, weights=values)
            interval = np.quantile(totals[draws].sum(1) / denominators, [.025, .975])
            return dict(percentage_points=float(values.mean() * 100),
                        ci95_pp=(interval * 100).tolist())

        section = dict(questions=int(mask.sum()), stories=len(sizes), metrics={})
        for index, metric in enumerate(("accuracy", "coverage", "room_error",
                                        "budget_exhaustion", "numeric_answer")):
            values = {key: data[mask, index] for key, data in predictions.items()}
            base_gain = values["base_unnumbered"] - values["base_numbered"]
            sft_gain = values["sft_unnumbered"] - values["sft_numbered"]
            section["metrics"][metric] = dict(
                counts={key: int(value.sum()) for key, value in values.items()},
                base_unnumbered_minus_numbered=estimate(base_gain),
                sft_unnumbered_minus_numbered=estimate(sft_gain),
                sft_minus_base_numbered=estimate(values["sft_numbered"] - values["base_numbered"]),
                sft_minus_base_unnumbered=estimate(
                    values["sft_unnumbered"] - values["base_unnumbered"]
                ),
                interaction=estimate(sft_gain - base_gain),
            )
        report[str(order)] = section
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--output", type=Path, default=RESULTS / "p139_20261218")
    parser.add_argument("--analyze-only", action="store_true")
    options = parser.parse_args()
    assert evaluation.digest(options.data) == DATA_SHA
    evaluation.ARCHIVE_SHA = DATA_SHA
    examples = json.loads(options.data.read_text())
    assert len(examples) == 1200
    indexed = list(enumerate(examples))
    numbered = rows_for(indexed)
    unnumbered = rows_for(indexed, strip_numbers=True)
    options.output.mkdir(parents=True, exist_ok=True)
    cfg = SimpleNamespace(source="auto", max_new_tokens=64, gpu_fraction=.75,
                          cpu_memory_gib=32)
    archive = RESULTS / "p137_20261218"
    sources = {}
    predictions = {}
    for model, path in (("base", options.base), ("sft", options.sft)):
        old, old_source = evaluation.read_records(archive, f"{model}_container", numbered)
        label = f"{model}_unnumbered"
        if not options.analyze_only:
            evaluation.generate(label, path, "local", options.output, unnumbered, cfg)
        new, new_source = evaluation.read_records(options.output, label, unnumbered)
        for key in ("files", "precision", "max_new_tokens", "chunk_size", "eos_ids",
                    "code", "gpus", "versions", "gpu_fraction", "cpu_memory_gib", "revision"):
            assert old_source["identity"][key] == new_source["identity"][key], key
        for arm, records, source in (("numbered", old, old_source),
                                     ("unnumbered", new, new_source)):
            scores = classify(records, examples)
            numeric = [bool(re.fullmatch(r"\d+\.?", r["text"].strip())) for r in records]
            predictions[f"{model}_{arm}"] = np.column_stack([scores, numeric])
            sources[f"{model}_{arm}"] = source["scores_sha256"]
    evaluation.write_json(options.output / "checkpoint_numbering.json", dict(
        claim_eligible=False, dataset_sha256=DATA_SHA, score_sha256=sources,
        strata=summarize(examples, predictions),
    ))


if __name__ == "__main__":
    main()
