#!/usr/bin/env python3
"""Analyze three-stage ownership diagnostics with story-cluster bootstrap."""
from __future__ import annotations
import argparse, json
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any
import numpy as np
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import score_acl2027_dual_person_ownership as response_mapping


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def boot(vals: list[float], seed: int, n: int = 10000) -> dict[str, Any]:
    if not vals:
        return {"estimate": None, "ci95": None, "n_base_scenarios": 0}
    a = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    b = a[rng.integers(0, len(a), size=(n, len(a)))].mean(axis=1)
    return {"estimate": float(a.mean()), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "n_base_scenarios": len(a), "bootstrap_unit": "base_id", "bootstrap_replicates": n}


def analyze(prompts: list[dict[str, Any]], labels: list[dict[str, Any]], scores: list[dict[str, Any]],
            seed: int = 20261224, n_boot: int = 10000) -> dict[str, Any]:
    p, l, s = ({x["row_id"]: x for x in rows} for rows in (prompts, labels, scores))
    if set(p) != set(l) or set(p) != set(s):
        raise ValueError("prompt/label/score IDs must match")
    response_mapping.validate_scored_generation_policy(scores)
    grouped: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(list)
    status = defaultdict(Counter)
    for rid, row in p.items():
        lab, sc = l[rid], s[rid]
        pred = sc.get("prediction") if sc.get("mapping_status") == "mapped" else None
        correct = float(pred == lab["gold"])
        key = (row["stage"], row["world"], row["query_role"], row["voice"], row["base_id"])
        grouped[key].append(correct)
        status[row["stage"]][sc.get("mapping_status", "missing_status")] += 1
    stages = sorted({row["stage"] for row in prompts})
    out: dict[str, Any] = {"interpretation": "behavioral localization across fresh contexts; not an internal causal trace",
                           "stages": {}}
    for si, stage in enumerate(stages):
        stage_out: dict[str, Any] = {"mapping_status_counts": dict(status[stage]), "by_world_role_voice": {}}
        for world in ("X", "Y", "Z"):
            for role in ("F", "J"):
                for voice in ("active", "passive"):
                    vals = [float(np.mean(v)) for (st, w, r, vo, _), v in grouped.items()
                            if st == stage and w == world and r == role and vo == voice]
                    stage_out["by_world_role_voice"][f"{world}/{role}/{voice}"] = boot(vals, seed + si, n_boot)
        # Compare each isolated probe with the combined direct-answer task on
        # matched story/world/role/voice cells. This is descriptive task
        # separation, not a causal decomposition of a single generation.
        paired_gaps: dict[str, list[float]] = defaultdict(list)
        for (st, world, role, voice, base_id), values in grouped.items():
            if st != stage:
                continue
            direct = grouped.get(("direct_answer", world, role, voice, base_id))
            if direct:
                paired_gaps[base_id].append(float(np.mean(values) - np.mean(direct)))
        stage_out["paired_accuracy_gap_from_direct"] = boot(
            [float(np.mean(v)) for v in paired_gaps.values()], seed + 100 + si, n_boot)
        out["stages"][stage] = stage_out
    id_correct: dict[tuple[str, str, str, str], float] = {}
    time_correct: dict[tuple[str, str, str, str], float] = {}
    paired_by_base: dict[str, list[float]] = defaultdict(list)
    concordance: Counter[str] = Counter()
    for rid, row in p.items():
        if row["stage"] not in {"source_selection_id", "source_selection_time"}:
            continue
        prediction = s[rid].get("prediction") if s[rid].get("mapping_status") == "mapped" else None
        correct = float(prediction == l[rid]["gold"])
        key = (row["base_id"], row["world"], row["query_role"], row["voice"])
        (id_correct if row["stage"] == "source_selection_id" else time_correct)[key] = correct
    for key, id_value in id_correct.items():
        if key not in time_correct:
            raise ValueError(f"missing timestamp source-selection pair: {key}")
        time_value = time_correct[key]
        paired_by_base[key[0]].append(id_value - time_value)
        concordance[{(1.0, 1.0): "both_correct", (1.0, 0.0): "id_only_correct",
                     (0.0, 1.0): "time_only_correct", (0.0, 0.0): "neither_correct"}[(id_value, time_value)]] += 1
    out["source_selection_interface_comparison"] = {
        "id_minus_timestamp_accuracy": boot([float(np.mean(v)) for v in paired_by_base.values()],
                                             seed + 500, n_boot),
        "paired_cell_count": sum(concordance.values()),
        "correctness_concordance_counts": dict(concordance),
        "note": "Same target source, two response renderings; isolates sensitivity to ID versus timestamp answer form.",
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()
    result = analyze(read(args.run_dir / "prompts.jsonl"), read(args.run_dir / "labels.jsonl"),
                     read(args.scores), args.seed, args.bootstrap)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
