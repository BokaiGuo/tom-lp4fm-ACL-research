#!/usr/bin/env python3
"""Paired world-level typed-topology contrast between two checkpoints."""
from __future__ import annotations

import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

from build_stage58_independent_topology_audit import AXES, FAMILIES, LENGTHS, bootstrap, holm_adjust


def world_gammas(path: str) -> dict[tuple[str, str], float]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parents = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    deltas = {}
    for group in parents.values():
        base = group[0]
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm = {row["linguistic_arm"]: row for row in group if row["linguistic_axis"] == axis}
            deltas[(base["crossed_item_id"], int(base["context_target_tokens"]), base["pressure_type"], axis)] = (
                float(by_arm[arm_b]["binding_margin"]) - float(by_arm[arm_a]["binding_margin"]))
    worlds = sorted({key[0] for key in deltas})
    result = {}
    for world in worlds:
        for axis in AXES:
            values = []
            for length in LENGTHS:
                role = deltas[(world, length, "role_decoy", axis)]
                obj = deltas[(world, length, "object_decoy", axis)]
                joint = deltas[(world, length, "role_object_decoy", axis)]
                values.append(joint - 0.5 * (role + obj))
            result[(world, axis)] = float(np.mean(values))
    return result


def two_sided_sign_flip(values: np.ndarray, rng: np.random.Generator, n: int) -> float:
    observed = abs(float(values.mean()))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n, len(values)))
    null = np.abs((signs * values).mean(axis=1))
    return float((np.count_nonzero(null >= observed) + 1) / (n + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruct", required=True); parser.add_argument("--base", required=True)
    parser.add_argument("--output-dir", required=True); args = parser.parse_args()
    left, right = world_gammas(args.instruct), world_gammas(args.base)
    if set(left) != set(right): raise ValueError("checkpoint keys do not align")
    rng = np.random.default_rng(5903)
    values = {axis: np.asarray([left[(world, axis)] - right[(world, axis)]
                                    for world in sorted({key[0] for key in left})]) for axis in AXES}
    raw = {axis: two_sided_sign_flip(v, rng, 100000) for axis, v in values.items()}
    adjusted = holm_adjust(raw); rows = []
    for axis, v in values.items():
        low, high = np.quantile(bootstrap(v, rng, 20000), [0.025, 0.975])
        rows.append({"linguistic_axis": axis, "n_paired_worlds": len(v),
                     "mean_gamma_instruct_minus_base": float(v.mean()),
                     "bootstrap_ci_low": float(low), "bootstrap_ci_high": float(high),
                     "two_sided_sign_flip_p": raw[axis], "holm_adjusted_p": adjusted[axis]})
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / "paired_checkpoint_contrast.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    decision = {"decision": "posthoc_paired_checkpoint_contrast_complete",
                "n_paired_worlds": len(next(iter(values.values()))),
                "holm_significant_axes": [row["linguistic_axis"] for row in rows if row["holm_adjusted_p"] <= .05],
                "allowed_now": "Report paired checkpoint differences as post-hoc descriptive evidence.",
                "forbidden_now": "Do not attribute differences causally to instruction tuning or claim model-family generality."}
    (out / "paired_checkpoint_contrast_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))

if __name__ == "__main__": main()
