#!/usr/bin/env python3
"""R3 ordinal additivity tests on the Experiment B 3 x 3 shot grid.

Implements ``measurement_robustness_inference_only.R3_double_cancellation`` of
``acl2027_workspace/behavioral_mainline_contract_20261122.json``. Pure analysis:
it reads per-world support values U(g) for each (pair-A level, pair-B level)
cell and never loads a model.

Input: either ``--scores`` with JSONL rows carrying ``world_id``, ``cell`` (a key
of ``GRID_LEVELS`` in the Experiment B builder) and ``U``, or ``--bank`` plus
``--model-scores`` from a scoring runner, from which ``U`` is computed on the
score scale: ``s(g) - max_{c != g} s(c)`` over licensed candidates. The second
path keeps one split (``--evaluation-split``), the fitting representations
(prose and table; ``--representation compact_symbolic`` for the held-out
family), and only (world, order, representation) groups whose ternary ``AB``
row is discriminating, the same subset as B1 and the Section 5.3 residual.
Rows are averaged within (world, cell) before the world-aggregated matrix is
formed.

Tests, all invariant to any strictly increasing transform of U:

* single-factor independence: the column order must be the same in every row,
  and the row order the same in every column;
* double cancellation for every assignment of the three row levels to
  (a1, a2, a3) and column levels to (b1, b2, b3):
  U(a2,b1) >= U(a1,b2) and U(a3,b2) >= U(a2,b3) imply U(a3,b1) >= U(a1,b3).

A violation's magnitude is how far the consequent fails, given that both
antecedents hold on the world-aggregated matrix. Uncertainty comes from a
world-cluster bootstrap; family-wise error across tested instances is
controlled by Holm. Only a Holm-significant violation licenses the wording
"non-additivity not removable by monotone rescaling".
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

LEVELS = (0, 1, 2)
GRID_LEVELS = {"zero": (0, 0), "A": (2, 0), "B": (0, 2), "AB": (2, 2),
               "grid_a1_b0": (1, 0), "grid_a0_b1": (0, 1), "grid_a1_b1": (1, 1),
               "grid_a1_b2": (1, 2), "grid_a2_b1": (2, 1)}
BOOTSTRAP = 2000
ALPHA = 0.05
SEED = 20261122

Matrix = dict[tuple[int, int], float]


def per_world_matrices(rows: Sequence[Mapping[str, Any]]) -> dict[str, Matrix]:
    acc: dict[str, dict[tuple[int, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["cell"] in GRID_LEVELS:
            acc[r["world_id"]][GRID_LEVELS[r["cell"]]].append(float(r["U"]))
    full = {}
    for wid, cells in acc.items():
        if len(cells) == 9:
            full[wid] = {k: statistics.fmean(v) for k, v in cells.items()}
    return full


def mean_matrix(mats: Sequence[Matrix]) -> Matrix:
    return {k: statistics.fmean(m[k] for m in mats) for k in itertools.product(LEVELS, LEVELS)}


def independence_violations(u: Matrix) -> list[dict[str, Any]]:
    """Pairs of rows (columns) whose strict ordering of two columns (rows) disagrees."""
    out = []
    for b1, b2 in itertools.combinations(LEVELS, 2):
        signs = {a: (u[(a, b1)] > u[(a, b2)]) - (u[(a, b1)] < u[(a, b2)]) for a in LEVELS}
        if {1, -1} <= set(signs.values()):
            out.append({"factor": "column_order_across_rows", "levels": [b1, b2], "signs": signs})
    for a1, a2 in itertools.combinations(LEVELS, 2):
        signs = {b: (u[(a1, b)] > u[(a2, b)]) - (u[(a1, b)] < u[(a2, b)]) for b in LEVELS}
        if {1, -1} <= set(signs.values()):
            out.append({"factor": "row_order_across_columns", "levels": [a1, a2], "signs": signs})
    return out


def dc_instances() -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    return [(ra, cb) for ra in itertools.permutations(LEVELS) for cb in itertools.permutations(LEVELS)]


def dc_magnitude(u: Matrix, ra: Sequence[int], cb: Sequence[int]) -> float | None:
    """Positive = consequent violated by that amount; None = antecedents do not both hold."""
    a1, a2, a3 = ra
    b1, b2, b3 = cb
    if u[(a2, b1)] >= u[(a1, b2)] and u[(a3, b2)] >= u[(a2, b3)]:
        return u[(a1, b3)] - u[(a3, b1)]
    return None


def holm(pvalues: Mapping[str, float], alpha: float = ALPHA) -> dict[str, bool]:
    order = sorted(pvalues, key=pvalues.get)  # type: ignore[arg-type]
    reject, m = {}, len(order)
    still = True
    for i, key in enumerate(order):
        still = still and pvalues[key] <= alpha / (m - i)
        reject[key] = still
    return reject


def analyze(rows: Sequence[Mapping[str, Any]], bootstrap: int = BOOTSTRAP, seed: int = SEED) -> dict[str, Any]:
    mats = per_world_matrices(rows)
    worlds = sorted(mats)
    if len(worlds) < 2:
        return {"world_count": len(worlds), "estimable": False,
                "reason": "fewer than two worlds with a complete 3 x 3 grid",
                "holm_significant_violations": [], "licensed_wording": "not_estimable"}
    u = mean_matrix([mats[w] for w in worlds])
    rng = random.Random(seed)
    boots = [mean_matrix([mats[rng.choice(worlds)] for _ in worlds]) for _ in range(bootstrap)]

    tested: dict[str, dict[str, Any]] = {}
    pvals: dict[str, float] = {}
    for ra, cb in dc_instances():
        mag = dc_magnitude(u, ra, cb)
        if mag is None or mag <= 0:
            continue
        key = f"a{''.join(map(str, ra))}_b{''.join(map(str, cb))}"
        draws = [dc_magnitude(b, ra, cb) for b in boots]
        vals = sorted(d if d is not None else 0.0 for d in draws)
        failures = sum(1 for d in draws if d is None or d <= 0)
        pvals[key] = (1 + failures) / (bootstrap + 1)
        tested[key] = {"magnitude": mag,
                       "ci95": [vals[int(0.025 * (bootstrap - 1))], vals[int(0.975 * (bootstrap - 1))]],
                       "bootstrap_p": pvals[key]}
    rejected = holm(pvals) if pvals else {}
    for key in tested:
        tested[key]["holm_significant"] = rejected[key]

    indep = independence_violations(u)
    significant = sorted(k for k, v in rejected.items() if v)
    return {
        "estimable": True,
        "world_count": len(worlds),
        "aggregated_matrix": {f"a{a}_b{b}": u[(a, b)] for a, b in sorted(u)},
        "independence_violations_on_aggregate": indep,
        "double_cancellation_instances_checked": len(dc_instances()),
        "double_cancellation_violations": tested,
        "holm_significant_violations": significant,
        "bootstrap": {"resamples": bootstrap, "unit": "world", "seed": seed, "alpha": ALPHA},
        "licensed_wording": ("non-additivity not removable by monotone rescaling"
                             if significant else "composition residual is removable (scale-relative)"),
        "notes": ["Independence violations are descriptive; only Holm-significant double-cancellation "
                  "violations change the licensed wording."],
    }


FITTING_REPRESENTATIONS = ("fluent_prose", "typed_table")


def u_rows(bank: Sequence[Mapping[str, Any]], scores: Sequence[Mapping[str, Any]], split: str,
           representations: Sequence[str]) -> list[dict[str, Any]]:
    """Score-scale U(g) per grid row, restricted to groups whose ternary AB row is discriminating."""
    by_id = {s["row_id"]: s for s in scores}
    keep = {(r["world_id"], r["order_index"], r["representation"]) for r in bank
            if r["split"] == split and r["cell"] == "AB" and r["test_record_type"] == "ternary"
            and not r["g_coincides_with"] and r["representation"] in representations}
    out = []
    for r in bank:
        key = (r["world_id"], r["order_index"], r["representation"])
        if key not in keep or r["cell"] not in GRID_LEVELS or r["row_id"] not in by_id:
            continue
        s, g = by_id[r["row_id"]]["scores"], r["target_role_g"]
        others = [c for c in r["licensed_roles"] if c != g]
        out.append({"world_id": r["world_id"], "cell": r["cell"], "U": s[g] - max(s[c] for c in others)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores", type=Path, help="JSONL with world_id, cell, U")
    src.add_argument("--bank", type=Path, help="Experiment B bank JSONL (with --model-scores)")
    parser.add_argument("--model-scores", type=Path, help="scores.jsonl from a scoring runner")
    parser.add_argument("--evaluation-split", choices=("discovery", "validation", "locked_test"), default="validation")
    parser.add_argument("--open-locked-test", action="store_true")
    parser.add_argument("--representation", choices=("fitting", "compact_symbolic"), default="fitting")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = parser.parse_args()
    if args.evaluation_split == "locked_test" and not args.open_locked_test:
        raise SystemExit("REFUSED: locked_test evaluation needs --open-locked-test (protocol: once, after freeze)")
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    if args.scores:
        rows = read(args.scores)
    else:
        if not args.model_scores:
            raise SystemExit("--bank needs --model-scores")
        reps = FITTING_REPRESENTATIONS if args.representation == "fitting" else ("compact_symbolic",)
        rows = u_rows(read(args.bank), read(args.model_scores), args.evaluation_split, reps)
    result = analyze(rows, args.bootstrap)
    result["input"] = str(args.scores or args.model_scores)
    result["evaluation_split"] = args.evaluation_split if args.bank else None
    result["representation"] = args.representation if args.bank else None
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("world_count", "holm_significant_violations", "licensed_wording")},
                     indent=2))


if __name__ == "__main__":
    main()
