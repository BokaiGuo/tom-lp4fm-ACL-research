#!/usr/bin/env python3
"""Analyze model-by-prompt-factor interactions in discovery smoke artifacts.

The input artifacts are exploratory and this analyzer deliberately labels its
output claim-ineligible.  It is a diagnostic for deciding whether pooled
candidate-set effects are confounded by task-description realization.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


FACTORS = ["model", "task_description", "topology"]
OUTCOMES = ["P", "F", "H"]


def _rows(path: Path, model: str) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row["model"] = model
            rows.append(row)
    return rows


def _rate(rows: list[dict[str, Any]], outcome: str) -> float:
    return float(np.mean([int(r[outcome]) for r in rows])) if rows else float("nan")


def _fit_interaction(rows: list[dict[str, Any]], outcome: str) -> dict[str, Any]:
    x = [[r[f] for f in FACTORS] for r in rows]
    y = np.asarray([int(r[outcome]) for r in rows], dtype=np.int64)
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), [0, 1, 2])],
        remainder="drop",
    )
    model = make_pipeline(
        pre,
        LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=20261122,
        ),
    )
    model.fit(x, y)
    pred = model.predict_proba(x)[:, 1]
    return {
        "outcome": outcome,
        "n_rows": len(rows),
        "observed_rate": float(np.mean(y)),
        "in_sample_log_loss": float(
            -np.mean(y * np.log(np.clip(pred, 1e-8, 1 - 1e-8))
            + (1 - y) * np.log(np.clip(1 - pred, 1e-8, 1 - 1e-8))
        )),
        "model_classes": model[-1].classes_.tolist(),
        "diagnostic_only": True,
    }


def analyze(inputs: dict[str, str]) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    for model, raw in inputs.items():
        all_rows.extend(_rows(Path(raw), model))
    if not all_rows:
        raise ValueError("no rows supplied")
    cell_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        key = "|".join(str(row[f]) for f in FACTORS)
        cell_rows[key].append(row)
    cells = []
    for key, rows in sorted(cell_rows.items()):
        values = {f: rows[0][f] for f in FACTORS}
        values.update(
            {
                "rows": len(rows),
                "P": _rate(rows, "P"),
                "F": _rate(rows, "F"),
                "H": _rate(rows, "H"),
            }
        )
        cells.append(values)
    pooled = {
        outcome: _rate(all_rows, outcome) for outcome in OUTCOMES
    }
    by_model = {
        model: {outcome: _rate([r for r in all_rows if r["model"] == model], outcome)
                for outcome in OUTCOMES}
        for model in inputs
    }
    by_task = {
        task: {outcome: _rate([r for r in all_rows if r["task_description"] == task], outcome)
               for outcome in OUTCOMES}
        for task in sorted({r["task_description"] for r in all_rows})
    }
    return {
        "schema_version": "acl2027_discovery_prompt_interaction_diagnostic_v1",
        "claim_eligible": False,
        "evidence_class": "real_data_exploratory_smoke",
        "diagnostic_only": True,
        "n_rows": len(all_rows),
        "n_worlds": len({r["stimulus_id"].split("__", 1)[0] for r in all_rows}),
        "factors": FACTORS,
        "outcomes": OUTCOMES,
        "pooled_rates": pooled,
        "rates_by_model": by_model,
        "rates_by_task_description": by_task,
        "cells": cells,
        "interaction_models": [_fit_interaction(all_rows, outcome) for outcome in OUTCOMES],
        "interpretation": (
            "Pooled rates are not a licensed scientific claim. The interaction model "
            "is a code/protocol diagnostic and must be frozen before confirmatory scoring."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--llama", required=True)
    parser.add_argument("--mistral", required=True)
    parser.add_argument("--phi", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = analyze(
        {
            "qwen25_7b_instruct": args.qwen,
            "llama32_3b_instruct": args.llama,
            "mistral7b_instruct_v03": args.mistral,
            "phi35_mini_instruct": args.phi,
        }
    )
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": args.output, "n_rows": result["n_rows"], "claim_eligible": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
