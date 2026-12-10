#!/usr/bin/env python3
"""Summarize an exploratory Goodfire-style source-gate activation smoke.

This deliberately performs no unit promotion and emits no scientific verdict.
It only checks that captured activation arrays align with binding margins and
reports exploratory Pearson associations for engineering diagnostics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    manifest = json.loads((run_dir / "final" / "run_manifest.json").read_text())
    if manifest.get("claim_eligible") is not False:
        raise ValueError("Smoke analyzer requires claim_eligible=false")
    behavior = []
    with (run_dir / "final" / "behavioral_discovery.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                behavior.append(json.loads(line))
    index = json.loads((run_dir / "final" / "activation_index.json").read_text())
    array_parts: dict[str, list[np.ndarray]] = {}
    for chunk in index["chunks"]:
        path = run_dir / chunk["path"]
        with np.load(path, allow_pickle=False) as loaded:
            for name in loaded.files:
                if name in {"stimulus_id", "metadata_json"}:
                    continue
                values = np.asarray(loaded[name])
                array_parts.setdefault(name, []).append(values)
    arrays = {name: np.concatenate(parts, axis=0) for name, parts in array_parts.items()}
    ids = [str(row["cell_id"]) for row in behavior]
    margins = np.asarray(
        [float(row["candidate_sequence_scores"]["queried_belief"] - max(
            row["candidate_sequence_scores"][role]
            for role in ("reality", "other_agent", "object_distractor")
        )) for row in behavior],
        dtype=np.float64,
    )
    if len(ids) != len(margins):
        raise ValueError("Behavioral row count mismatch")
    top: list[dict[str, object]] = []
    for name, values in sorted(arrays.items()):
        if values.shape[0] != len(margins):
            raise ValueError(f"Activation row mismatch for {name}")
        centered = values.astype(np.float64) - values.mean(axis=0, keepdims=True)
        target = margins - margins.mean()
        denom = np.sqrt((centered * centered).sum(axis=0) * (target * target).sum())
        corr = np.divide(centered.T @ target, denom, out=np.zeros(values.shape[1]), where=denom > 0)
        for unit in np.argsort(np.abs(corr))[-3:][::-1]:
            top.append({"activation": name, "unit": int(unit), "pearson_r": float(corr[unit])})
    top.sort(key=lambda item: abs(float(item["pearson_r"])), reverse=True)
    result = {
        "schema_version": "acl2027_goodfire_e1_smoke_summary_v1",
        "evidence_class": "real_data_exploratory_smoke",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "run_manifest_sha256": None,
        "rows": len(behavior),
        "unique_stimulus_ids": len(set(ids)),
        "margin_min": float(margins.min()),
        "margin_max": float(margins.max()),
        "activation_arrays": len(arrays),
        "activation_shapes": {name: list(values.shape) for name, values in sorted(arrays.items())},
        "top_exploratory_associations": top[:20],
        "interpretation": "Engineering alignment only; one world is insufficient for unit discovery, promotion, or mechanism claims.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
