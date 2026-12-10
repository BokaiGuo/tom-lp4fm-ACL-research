#!/usr/bin/env python3
"""R1, R2, and R4 robustness analyses for the behavioral mainline (no model, no inference).

Implements ``measurement_robustness_inference_only`` R1, R2, and R4 of
``acl2027_workspace/behavioral_mainline_contract_20261122.json`` on one
checkpoint's scored rows. Gate statistics are the same as in
``analyze_acl2027_behavioral_mainline_gates.py`` (A1 consistent-minus-control
contrasts, B1 E^B-minus-rival margins), computed on fitting-family rows only.

R1 (``r1``): the decision CI comes from a two-way cluster bootstrap that
resamples worlds and, independently, each construction's wording variants.
A resampled variant contributes the worlds that used it, once per draw. The
CI excludes 0 above or the gate is labeled wording-conditional (if it passed
under world-only resampling). Variance components are descriptive: for each
construction, the between-variant variance of world-level outcome means,
next to the between-world variance.

R2 (``r2``): the A1 and B1 statistics are recomputed on the pseudoword bank.
A gate that passes on natural wording but not on pseudowords is labeled
lexically mediated. The A 0-shot pseudoword rate is reported against the
uniform baseline (1/4 over the four candidates).

R4 (``r4``): agreement of the parsed greedy answer with the logit winner W_i,
UNPARSEABLE rate, and E_i under generation, on the R4 sample. Agreement below
0.80 labels the checkpoint's gate results logit-readout-specific.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analyze_acl2027_behavioral_mainline_gates import (  # noqa: E402
    A_CONTROLS,
    B1_RIVALS,
    BOOTSTRAP,
    CONSISTENT_REFERENCE,
    FITTING_REPRESENTATIONS,
    SEED,
    SHOT_LEVELS,
    gate_a1,
    gate_b1,
    join,
    only,
    read_jsonl,
)
from scripts.build_acl2027_r4_generation_sentinel import UNPARSEABLE, parse_generation  # noqa: E402

AGREEMENT_THRESHOLD = 0.80
UNIFORM_BASELINE = 0.25


# ------------------------------------------------------------------ per-world gate statistics


def a1_world_values(rows: Sequence[Mapping[str, Any]], split: str, control: str) -> dict[str, dict[int, float]]:
    """Per world and k: mean consistent E_i minus mean control E_i (matched representation)."""
    cells: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["split"] == split and r["k"] in SHOT_LEVELS and r["bank_type"] in ("consistent", control):
            cells[(r["world_id"], r["representation"], r["k"])][r["bank_type"]].append(
                float(r["_winner"] == CONSISTENT_REFERENCE))
    out: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (w, _rep, k), c in cells.items():
        if c["consistent"] and c[control]:
            out[w][k].append(float(np.mean(c["consistent"]) - np.mean(c[control])))
    return {w: {k: float(np.mean(v)) for k, v in ks.items()} for w, ks in out.items()}


def a1_from_worlds(values: Mapping[str, Mapping[int, float]], worlds: Sequence[str]) -> float | None:
    per_k: dict[int, list[float]] = defaultdict(list)
    for w in worlds:
        for k, v in values.get(w, {}).items():
            per_k[k].append(v)
    return float(np.mean([np.mean(v) for v in per_k.values()])) if per_k else None


def b1_world_values(rows: Sequence[Mapping[str, Any]], split: str, rival: str) -> dict[str, list[float]]:
    """Per world: E^B minus agreement with ``rival``, one value per discriminating AB row."""
    out: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if (r["split"] == split and r["cell"] == "AB" and r["test_record_type"] == "ternary"
                and not r["g_coincides_with"]):
            pred = r["rival_predictions"].get(rival)
            out[r["world_id"]].append(float(r["_winner"] == r["target_role_g"])
                                      - float(pred is not None and r["_winner"] == pred))
    return out


def b1_from_worlds(values: Mapping[str, Sequence[float]], worlds: Sequence[str]) -> float | None:
    items = [x for w in worlds for x in values.get(w, [])]
    return float(np.mean(items)) if items else None


# ------------------------------------------------------------------ R1


def world_wording(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        v = r.get("r1_wording_variants")
        if v is None:
            raise ValueError(f"{r['row_id']}: no r1_wording_variants; R1 needs a bank built with --r1-approval")
        if out.setdefault(r["world_id"], v) != v:
            raise ValueError(f"{r['world_id']}: more than one wording within a world")
    return out


def two_way_draw(rng: random.Random, worlds: Sequence[str], wording: Mapping[str, Mapping[str, int]]) -> list[str]:
    """Worlds resampled, then kept with multiplicity equal to how often each construction's variant was drawn.

    For every construction, variants used by the sampled worlds are resampled with replacement; a world's
    weight is the product over constructions of its variant's draw count. Worlds are returned repeated by weight.
    """
    sampled = [rng.choice(worlds) for _ in worlds]
    weight = {i: 1 for i in range(len(sampled))}
    constructions = sorted(next(iter(wording.values())))
    for c in constructions:
        variants = sorted({wording[w][c] for w in sampled})
        drawn = [rng.choice(variants) for _ in variants]
        count = {v: drawn.count(v) for v in variants}
        for i, w in enumerate(sampled):
            weight[i] *= count[wording[w][c]]
    return [w for i, w in enumerate(sampled) for _ in range(weight[i])]


def ci(stat: Callable[[Sequence[str]], float | None], draws: Sequence[Sequence[str]], point: float | None) -> dict[str, Any]:
    vals = sorted(v for v in (stat(d) for d in draws if d) if v is not None)
    if point is None or not vals:
        return {"estimate": point, "ci95": None}
    lo, hi = vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]
    return {"estimate": point, "ci95": [lo, hi], "excludes_zero_above": lo > 0, "valid_draws": len(vals)}


def variance_components(world_means: Mapping[str, float], wording: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    ws = [w for w in world_means if w in wording]
    if len(ws) < 2:
        return {}
    out = {"between_world_variance": float(np.var([world_means[w] for w in ws], ddof=1))}
    for c in sorted(next(iter(wording.values()))):
        groups: dict[int, list[float]] = defaultdict(list)
        for w in ws:
            groups[wording[w][c]].append(world_means[w])
        means = [np.mean(g) for g in groups.values()]
        out[f"between_variant_variance:{c}"] = float(np.var(means, ddof=1)) if len(means) > 1 else 0.0
    return out


def r1(rows: Sequence[Mapping[str, Any]], experiment: str, split: str, bootstrap: int = BOOTSTRAP,
       seed: int = SEED) -> dict[str, Any]:
    fit = only(rows, FITTING_REPRESENTATIONS)
    wording = world_wording([r for r in fit if r["split"] == split])
    worlds = sorted(wording)
    rng = random.Random(seed)
    two_way = [two_way_draw(rng, worlds, wording) for _ in range(bootstrap)]
    rng = random.Random(seed)
    one_way = [[rng.choice(worlds) for _ in worlds] for _ in range(bootstrap)]
    contrasts: dict[str, Any] = {}
    if experiment == "A":
        for control in A_CONTROLS:
            vals = a1_world_values(fit, split, control)
            stat = lambda ws, vals=vals: a1_from_worlds(vals, ws)  # noqa: E731
            point = stat(worlds)
            means = {w: float(np.mean(list(v.values()))) for w, v in vals.items()}
            contrasts[f"consistent_minus_{control}"] = {
                "world_only": ci(stat, one_way, point), "two_way": ci(stat, two_way, point),
                "variance_components": variance_components(means, wording)}
    else:
        for rival in B1_RIVALS:
            vals = b1_world_values(fit, split, rival)
            stat = lambda ws, vals=vals: b1_from_worlds(vals, ws)  # noqa: E731
            point = stat(worlds)
            means = {w: float(np.mean(v)) for w, v in vals.items() if v}
            contrasts[f"E_B_minus_{rival}"] = {
                "world_only": ci(stat, one_way, point), "two_way": ci(stat, two_way, point),
                "variance_components": variance_components(means, wording)}
    two = all(c["two_way"].get("excludes_zero_above") is True for c in contrasts.values())
    one = all(c["world_only"].get("excludes_zero_above") is True for c in contrasts.values())
    label = "passes_two_way" if two else ("wording_conditional" if one else "does_not_pass")
    return {"gate": "A1" if experiment == "A" else "B1", "contrasts": contrasts, "label": label,
            "worlds": len(worlds), "bootstrap": {"resamples": bootstrap, "seed": seed,
                                                  "two_way": "worlds x variants within each construction"}}


# ------------------------------------------------------------------ R2


def r2(natural: Sequence[Mapping[str, Any]], pseudo: Sequence[Mapping[str, Any]], experiment: str,
       split: str) -> dict[str, Any]:
    nat, pse = only(natural, FITTING_REPRESENTATIONS), only(pseudo, FITTING_REPRESENTATIONS)
    gate = gate_a1 if experiment == "A" else gate_b1
    n, p = gate(nat, split), gate(pse, split)
    if n.get("pass") and not p.get("pass"):
        label = "lexically_mediated"
    elif n.get("pass") and p.get("pass"):
        label = "present_in_both_arms"
    elif p.get("pass"):
        label = "pseudoword_only"
    else:
        label = "absent_in_natural_wording"
    out = {"gate": "A1" if experiment == "A" else "B1", "natural": n, "pseudoword": p, "label": label}
    if experiment == "A":
        zero = [r for r in pse if r["split"] == split and r["bank_type"] == "zero_shot"]
        if zero:
            rates = {role: float(np.mean([r["_winner"] == role for r in zero]))
                     for role in ("queried_belief", "reality", "other_agent", "object_distractor")}
            out["zero_shot_pseudoword_winner_rates"] = rates
            out["zero_shot_max_deviation_from_uniform"] = max(abs(v - UNIFORM_BASELINE) for v in rates.values())
    return out


# ------------------------------------------------------------------ R4


def r4(rows: Sequence[Mapping[str, Any]], generations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``generations``: rows with ``row_id`` and ``text`` (decoded continuation)."""
    by_id = {r["row_id"]: r for r in rows}
    agree = unparse = e_gen = e_logit = 0
    n = 0
    for g in generations:
        r = by_id.get(g["row_id"])
        if r is None:
            continue
        licensed = r.get("licensed_roles") or list(r["candidate_answers"])
        parsed = parse_generation(g["text"], r["candidate_answers"], licensed)
        target = r.get("target_role_g") or r.get("target_role")
        n += 1
        agree += parsed == r["_winner"]
        unparse += parsed == UNPARSEABLE
        if target:
            e_gen += parsed == target
            e_logit += r["_winner"] == target
    if not n:
        return {"rows": 0, "label": "not_estimable"}
    agreement = agree / n
    return {"rows": n, "agreement_with_W": agreement, "unparseable_rate": unparse / n,
            "E_under_generation": e_gen / n, "E_under_logit": e_logit / n, "threshold": AGREEMENT_THRESHOLD,
            "label": "logit_readout_specific" if agreement < AGREEMENT_THRESHOLD else "readouts_agree"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="analysis", required=True)
    for name in ("r1", "r2", "r4"):
        p = sub.add_parser(name)
        p.add_argument("--experiment", choices=("A", "B"), required=name != "r4")
        p.add_argument("--bank", type=Path, required=True)
        p.add_argument("--scores", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--evaluation-split", choices=("discovery", "validation", "locked_test"), default="validation")
        p.add_argument("--open-locked-test", action="store_true")
        if name == "r2":
            p.add_argument("--pseudo-bank", type=Path, required=True)
            p.add_argument("--pseudo-scores", type=Path, required=True)
        if name == "r4":
            p.add_argument("--generations", type=Path, required=True)
    args = parser.parse_args()
    if args.evaluation_split == "locked_test" and not args.open_locked_test:
        raise SystemExit("REFUSED: locked_test evaluation needs --open-locked-test (protocol: once, after freeze)")
    rows = join(read_jsonl(args.bank), read_jsonl(args.scores))
    if args.analysis == "r1":
        result = r1(rows, args.experiment, args.evaluation_split)
    elif args.analysis == "r2":
        pseudo = join(read_jsonl(args.pseudo_bank), read_jsonl(args.pseudo_scores))
        result = r2(rows, pseudo, args.experiment, args.evaluation_split)
    else:
        gens = [g for g in read_jsonl(args.generations)]
        result = r4([r for r in rows if r["split"] == args.evaluation_split], gens)
    result.update({"analysis": args.analysis, "evaluation_split": args.evaluation_split, "claim_eligible": False})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"analysis": args.analysis, "label": result.get("label")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
