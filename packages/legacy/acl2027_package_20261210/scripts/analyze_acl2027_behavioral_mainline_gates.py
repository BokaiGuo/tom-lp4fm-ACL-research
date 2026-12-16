#!/usr/bin/env python3
"""Gate A1, A2, B1, and C1 analysis for the behavioral mainline (no model, no inference).

Implements Sections 3.4, 4, 5.2-5.4, and 6 of
``docs/research/acl2027_behavioral_mainline_protocol_20261122.md`` on one
checkpoint's scored rows. Inputs are a bank JSONL and the ``scores.jsonl``
written by a scoring runner (``row_id``, ``scores`` per role, ``winner_role``;
``TIE`` counts as wrong). A1, A2, and B1 use the fitting families (fluent prose
and typed table); C1 recomputes the A1 or B1 contrast on the held-out compact
symbolic rows.

Conventions fixed here (not stated in the protocol, recorded in the output):

* A1: ``E_i`` for relation-shuffled and irrelevant rows is scored against the
  consistent banks' reference role (``queried_belief``), matched on world,
  representation, and ``k``. The gate needs the world-cluster CI of both
  differences (consistent minus each control, averaged over ``k``) above 0.
* A2: fitted on consistent and conflicting rows, the rows where ``C_sep`` is
  defined. Shot count and position enter as categories. Surface similarity
  uses the scored checkpoint's tokenizer: the key in the bank's
  ``tokenization`` map given by ``--surface-tokenizer``, or, for a checkpoint
  outside the primary panel (OLMo), ``--surface-tokenizer-path``, which
  recomputes the max token-set Jaccard between each demonstration and the
  test record exactly as the bank builder does.
* B1 rivals: the six named in Section 5.2 (``B1_RIVALS``). A rival with no
  prediction for a row (``None``) does not agree with the winner on that row.
* C1: evaluated for each of A1 and B1 that passes. Transfer means the
  held-out contrast has the same sign as on the fitting families and its
  world-cluster CI is above 0. For A1 both control contrasts must transfer;
  for B1 every rival margin must.
* Residual: a (world, order, representation) group enters when its ternary
  ``AB`` row is discriminating; the zero/A/B rows of that group enter with it,
  since they share the same test record.

The evaluation split defaults to ``validation``. Evaluating ``locked_test``
requires ``--open-locked-test``; the protocol allows that once, after the
freeze.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

BOOTSTRAP = 2000
SEED = 20261123
CONSISTENT_REFERENCE = "queried_belief"
A_CONTROLS = ("relation_shuffled", "irrelevant")
A2_BANKS = ("consistent", "conflicting")
SHOT_LEVELS = (1, 2, 4)
POSITIONS = ("early", "middle", "late")
REPRESENTATIONS = ("fluent_prose", "typed_table")
FITTING_REPRESENTATIONS = REPRESENTATIONS
HELD_OUT_REPRESENTATION = "compact_symbolic"
# Section 5.2: the non-compositional rivals. ``transitive_composition`` in the bank is g itself.
B1_RIVALS = ("majority_mention", "last_mentioned", "first_mentioned", "first_demo_source", "last_demo_source",
             "queried_belief_prior")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def join(bank: Sequence[Mapping[str, Any]], scores: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_id = {s["row_id"]: s for s in scores}
    return [{**r, "_winner": by_id[r["row_id"]]["winner_role"], "_scores": by_id[r["row_id"]]["scores"],
             "_prompt_tokens": by_id[r["row_id"]].get("prompt_token_count")}
            for r in bank if r["row_id"] in by_id]


def cluster_bootstrap(worlds: Sequence[str], stat: Callable[[Sequence[str]], float | None],
                      n: int = BOOTSTRAP, seed: int = SEED) -> dict[str, Any]:
    """Point estimate and percentile 95% CI, resampling worlds with replacement."""
    uniq = sorted(set(worlds))
    point = stat(uniq)
    rng = random.Random(seed)
    draws = [d for d in (stat([rng.choice(uniq) for _ in uniq]) for _ in range(n)) if d is not None]
    draws.sort()
    if point is None or not draws:
        return {"estimate": point, "ci95": None, "worlds": len(uniq)}
    lo, hi = draws[int(0.025 * (len(draws) - 1))], draws[int(0.975 * (len(draws) - 1))]
    return {"estimate": point, "ci95": [lo, hi], "worlds": len(uniq), "excludes_zero_above": lo > 0}


# ------------------------------------------------------------------ Gate A1


def gate_a1(rows: Sequence[Mapping[str, Any]], split: str) -> dict[str, Any]:
    rs = [r for r in rows if r["split"] == split and r["k"] in SHOT_LEVELS]
    cells: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rs:
        if r["bank_type"] == "consistent" or r["bank_type"] in A_CONTROLS:
            cells[(r["world_id"], r["representation"], r["k"])][r["bank_type"]].append(
                float(r["_winner"] == CONSISTENT_REFERENCE))
    by_world: dict[str, list[tuple]] = defaultdict(list)
    for key in cells:
        by_world[key[0]].append(key)

    def diff(control: str) -> Callable[[Sequence[str]], float | None]:
        def stat(ws: Sequence[str]) -> float | None:
            per_k: dict[int, list[float]] = defaultdict(list)
            for w in ws:
                for key in by_world[w]:
                    c = cells[key]
                    if c["consistent"] and c[control]:
                        per_k[key[2]].append(np.mean(c["consistent"]) - np.mean(c[control]))
            return float(np.mean([np.mean(v) for v in per_k.values()])) if per_k else None
        return stat

    worlds = list(by_world)
    out = {f"consistent_minus_{c}": cluster_bootstrap(worlds, diff(c)) for c in A_CONTROLS}
    out["pass"] = all(v.get("excludes_zero_above") is True for v in out.values())
    out["reference_role"] = CONSISTENT_REFERENCE
    return out


# ------------------------------------------------------------------ Gate A2


def add_local_surface(rows: Sequence[dict[str, Any]], tokenizer_path: Path, corpus_dir: Path, key: str) -> None:
    """Add ``tokenization[key]`` with surface similarity and prompt length under a local tokenizer."""
    import sys

    from transformers import AutoTokenizer

    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from scripts import build_acl2027_behavioral_mainline_banks as A

    tok = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    A.load_field_label_map(corpus_dir)
    worlds = {w["world_id"]: w for w in A.read_jsonl(corpus_dir / "world_split_manifest.jsonl")}
    cache: dict[str, set[int]] = {}

    def ids(text: str) -> set[int]:
        if text not in cache:
            cache[text] = set(tok.encode(text, add_special_tokens=False))
        return cache[text]

    for r in rows:
        if "bank_type" not in r:
            continue
        w = worlds[r["world_id"]]
        if "r1_wording_variants" in r:
            A.R1.set_world_wording(w, {c: {w["split"]: [i]} for c, i in r["r1_wording_variants"].items()})
        else:
            A.R1.set_world_wording(None, None)
        record = "\n".join(A.record_lines(w, r["representation"], r["record_order"]))
        # The context blocks the builder compared with the test record: demonstrations, or the
        # token-matched filler blocks of an irrelevant bank (one per replaced demonstration).
        blocks = r["prompt"].split("\n\n")
        demos = [b for b in blocks if b.startswith("DEMONSTRATION") or b.startswith("Irrelevant note:")]
        surface = max((A.jaccard(ids(d), ids(record)) for d in demos), default=0.0)
        r["tokenization"][key] = {"surface_similarity": round(surface, 6),
                                  "prompt_token_count": len(tok.encode(r["prompt"], add_special_tokens=False))}


def a2_features(r: Mapping[str, Any], surface_tokenizer: str, with_csep: bool) -> list[float]:
    tok = r["tokenization"][surface_tokenizer]
    prompt_tokens = r["_prompt_tokens"] if r["_prompt_tokens"] is not None else tok["prompt_token_count"]
    x = [1.0]
    x += [float(r["k"] == k) for k in SHOT_LEVELS[1:]]
    x += [float(tok["surface_similarity"]), float(r["diversity"]), float(prompt_tokens) / 1000.0]
    x += [float(r["representation"] == REPRESENTATIONS[1])]
    x += [float(r["position"] == p) for p in POSITIONS[1:]]
    if with_csep:
        x.append(float(r["c_sep"]))
    return x


def a2_outcome(r: Mapping[str, Any]) -> float:
    return float(r["_winner"] == r["target_role"])


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-4, iters: int = 100) -> tuple[np.ndarray, bool]:
    """Newton-Raphson with a tiny ridge on non-intercept terms."""
    beta = np.zeros(X.shape[1])
    penalty = np.full(X.shape[1], l2)
    penalty[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        grad = X.T @ (p - y) + penalty * beta
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            return beta, True
    return beta, False


def log_loss(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> np.ndarray:
    p = np.clip(1 / (1 + np.exp(-np.clip(X @ beta, -30, 30))), 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def gate_a2(rows: Sequence[Mapping[str, Any]], split: str, surface_tokenizer: str) -> dict[str, Any]:
    use = [r for r in rows if r["bank_type"] in A2_BANKS and r.get("c_sep") is not None and r["target_role"]]
    fit = [r for r in use if r["split"] == "discovery"]
    ev = [r for r in use if r["split"] == split]
    if not fit or not ev:
        return {"pass": False, "reason": "no discovery or evaluation rows"}
    y_fit = np.array([a2_outcome(r) for r in fit])
    betas, converged = {}, {}
    for name, with_csep in (("M0", False), ("M1", True)):
        X = np.array([a2_features(r, surface_tokenizer, with_csep) for r in fit])
        betas[name], converged[name] = fit_logistic(X, y_fit)
    X0 = np.array([a2_features(r, surface_tokenizer, False) for r in ev])
    X1 = np.array([a2_features(r, surface_tokenizer, True) for r in ev])
    y_ev = np.array([a2_outcome(r) for r in ev])
    gain = log_loss(X0, y_ev, betas["M0"]) - log_loss(X1, y_ev, betas["M1"])  # > 0 means M1 better
    idx_by_world: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(ev):
        idx_by_world[r["world_id"]].append(i)

    def stat(ws: Sequence[str]) -> float:
        idx = [i for w in ws for i in idx_by_world[w]]
        return float(np.mean(gain[idx]))

    boot = cluster_bootstrap(list(idx_by_world), stat)
    coef = float(betas["M1"][-1])
    return {"mean_log_loss_M0_minus_M1": boot, "c_sep_coefficient_discovery": coef,
            "converged": converged, "fit_rows": len(fit), "evaluation_rows": len(ev),
            "surface_tokenizer": surface_tokenizer,
            "pass": boot.get("excludes_zero_above") is True and coef > 0 and all(converged.values())}


# ------------------------------------------------------------------ Gate B1 and B diagnostics


def gate_b1(rows: Sequence[Mapping[str, Any]], split: str) -> dict[str, Any]:
    rs = [r for r in rows if r["split"] == split and r["cell"] == "AB" and r["test_record_type"] == "ternary"
          and not r["g_coincides_with"]]
    if not rs:
        return {"pass": False, "reason": "empty discriminating subset"}
    missing = [rv for rv in B1_RIVALS if not any(rv in r["rival_predictions"] for r in rs)]
    if missing:
        raise ValueError(f"bank lacks rival predictions: {missing}")
    rivals = list(B1_RIVALS)
    by_world: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rs:
        by_world[r["world_id"]].append(r)

    def rate(ws: Sequence[str], hit: Callable[[Mapping[str, Any]], bool]) -> float:
        items = [r for w in ws for r in by_world[w]]
        return float(np.mean([hit(r) for r in items]))

    def e_b(r: Mapping[str, Any]) -> bool:
        return r["_winner"] == r["target_role_g"]

    out: dict[str, Any] = {"discriminating_rows": len(rs), "E_B": cluster_bootstrap(list(by_world),
                                                                                    lambda ws: rate(ws, e_b))}
    margins = {}
    for rv in rivals:
        def stat(ws: Sequence[str], rv: str = rv) -> float:
            return rate(ws, e_b) - rate(ws, lambda r: r["rival_predictions"].get(rv) is not None
                                        and r["_winner"] == r["rival_predictions"][rv])
        margins[rv] = cluster_bootstrap(list(by_world), stat)
    out["E_B_minus_rival_agreement"] = margins
    out["pass"] = all(m.get("excludes_zero_above") is True for m in margins.values())
    return out


def support(scores: Mapping[str, float], licensed: Sequence[str], g: str, scale: str, winner: str) -> float:
    s = {r: scores[r] for r in licensed}
    others = [r for r in s if r != g]
    if scale == "score":
        return s[g] - max(s[r] for r in others)
    if scale == "probability":
        m = max(s.values())
        z = sum(math.exp(v - m) for v in s.values())
        p = {r: math.exp(v - m) / z for r, v in s.items()}
        return p[g] - max(p[r] for r in others)
    if scale == "rank":
        return -float(sum(1 for r in others if s[r] > s[g]))
    if scale == "top1":
        return float(winner == g)
    raise ValueError(scale)


def b_residual(rows: Sequence[Mapping[str, Any]], split: str) -> dict[str, Any]:
    """Secondary composition residual on four scales (Section 5.3)."""
    groups: dict[tuple, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r["split"] == split and r["cell"] in ("zero", "A", "B", "AB"):
            groups[(r["world_id"], r["order_index"], r["representation"])][r["cell"]] = r
    full = {k: v for k, v in groups.items() if len(v) == 4 and not v["AB"]["g_coincides_with"]}
    by_world: dict[str, list[tuple]] = defaultdict(list)
    for k in full:
        by_world[k[0]].append(k)
    out = {}
    for scale in ("score", "probability", "rank", "top1"):
        def rho(key: tuple, scale: str = scale) -> float:
            u = {c: support(r["_scores"], r["licensed_roles"], r["target_role_g"], scale, r["_winner"])
                 for c, r in full[key].items()}
            return (u["AB"] - u["zero"]) - (u["A"] - u["zero"]) - (u["B"] - u["zero"])

        def stat(ws: Sequence[str]) -> float | None:
            vals = [rho(k) for w in ws for k in by_world[w]]
            return float(np.mean(vals)) if vals else None
        res = cluster_bootstrap(list(by_world), stat)
        res["excludes_zero_below"] = bool(res["ci95"] and res["ci95"][1] < 0)
        out[scale] = res
    signs = {s: (1 if v.get("excludes_zero_above") else -1 if v["excludes_zero_below"] else 0) for s, v in out.items()}
    if len(set(signs.values())) == 1 and 0 not in signs.values():
        reading = "directional"
    elif signs["score"] == signs["probability"] != 0 and (signs["rank"] != signs["score"] or signs["top1"] != signs["score"]):
        reading = "continuous_scale_residual"
    elif len({v for v in signs.values() if v != 0}) > 1:
        reading = "scale_sensitive"
    else:
        reading = "no_direction"
    return {"scales": out, "groups": len(full), "reading": reading}


def b_diagnostics(rows: Sequence[Mapping[str, Any]], split: str) -> dict[str, Any]:
    """Held-out binary and explicit-rule rates (Section 5.4), descriptive."""
    rs = [r for r in rows if r["split"] == split]
    out = {}
    for cell in ("heldout_binary_A", "heldout_binary_B", "explicit_rule", "AB", "zero"):
        items = [r for r in rs if r["cell"] == cell and (cell.startswith("heldout") or not r["g_coincides_with"])]
        if items:
            by_world: dict[str, list] = defaultdict(list)
            for r in items:
                by_world[r["world_id"]].append(float(r["_winner"] == r["target_role_g"]))
            out[cell] = cluster_bootstrap(list(by_world), lambda ws, b=by_world: float(
                np.mean([x for w in ws for x in b[w]])))
    return out


def only(rows: Sequence[Mapping[str, Any]], representations: Sequence[str]) -> list[Mapping[str, Any]]:
    return [r for r in rows if r["representation"] in representations]


def transfer(fit: Mapping[str, Any], held: Mapping[str, Any]) -> dict[str, Any]:
    """Same sign as the fitting-family estimate and held-out CI above 0."""
    est, ci = held.get("estimate"), held.get("ci95")
    if est is None or ci is None:
        verdict = "not_estimable"
    elif ci[0] > 0 and (fit.get("estimate") or 0) > 0:
        verdict = "transfers"
    elif ci[1] < 0:
        verdict = "sign_reversal"
    else:
        verdict = "not_shown_to_transfer"
    return {"fitting": fit, "held_out": held, "verdict": verdict}


def gate_c1(rows: Sequence[Mapping[str, Any]], split: str, experiment: str,
            fitting_result: Mapping[str, Any]) -> dict[str, Any]:
    held = only(rows, (HELD_OUT_REPRESENTATION,))
    if not held:
        return {"evaluated": False, "reason": "no held-out compact_symbolic rows"}
    if experiment == "A":
        if not fitting_result["pass"]:
            return {"evaluated": False, "reason": "A1 did not pass on the fitting families"}
        h = gate_a1(held, split)
        parts = {k: transfer(fitting_result[k], h[k]) for k in fitting_result if k.startswith("consistent_minus_")}
    else:
        if not fitting_result["pass"]:
            return {"evaluated": False, "reason": "B1 did not pass on the fitting families"}
        h = gate_b1(held, split)
        if "E_B_minus_rival_agreement" not in h:
            return {"evaluated": True, "pass": False, "reason": h.get("reason")}
        parts = {k: transfer(fitting_result["E_B_minus_rival_agreement"][k], v)
                 for k, v in h["E_B_minus_rival_agreement"].items()}
    verdicts = {v["verdict"] for v in parts.values()}
    return {"evaluated": True, "contrasts": parts, "pass": verdicts == {"transfers"},
            "sign_reversal": "sign_reversal" in verdicts}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=("A", "B"), required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-split", choices=("discovery", "validation", "locked_test"), default="validation",
                        help="discovery is for rehearsal and diagnostics; gates are evaluated on validation, then locked_test once")
    parser.add_argument("--open-locked-test", action="store_true")
    parser.add_argument("--surface-tokenizer", default="qwen25_7b_instruct",
                        help="tokenizer key in the bank's tokenization map for A2 surface similarity")
    parser.add_argument("--surface-tokenizer-path", type=Path,
                        help="local tokenizer dir for a checkpoint outside the primary panel (computes A2 surface)")
    parser.add_argument("--corpus-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "runs/acl2027_fresh_controlled_corpus_draft_20261120")
    args = parser.parse_args()
    if args.evaluation_split == "locked_test" and not args.open_locked_test:
        raise SystemExit("REFUSED: locked_test evaluation needs --open-locked-test (protocol: once, after freeze)")
    rows = join(read_jsonl(args.bank), read_jsonl(args.scores))
    split = args.evaluation_split
    if args.surface_tokenizer_path and args.experiment == "A":
        args.surface_tokenizer = "local:" + args.surface_tokenizer_path.name
        add_local_surface(rows, args.surface_tokenizer_path, args.corpus_dir, args.surface_tokenizer)
    fitting = only(rows, FITTING_REPRESENTATIONS)
    if args.experiment == "A":
        result = {"A1": gate_a1(fitting, split), "A2": gate_a2(fitting, split, args.surface_tokenizer)}
        result["C1"] = gate_c1(rows, split, "A", result["A1"])
    else:
        result = {"B1": gate_b1(fitting, split), "residual": b_residual(fitting, split),
                  "diagnostics": b_diagnostics(fitting, split)}
        result["C1"] = gate_c1(rows, split, "B", result["B1"])
    result.update({"experiment": args.experiment, "evaluation_split": split, "rows_joined": len(rows),
                   "bootstrap": {"resamples": BOOTSTRAP, "unit": "world", "seed": SEED},
                   "claim_eligible": False, "note": "claim eligibility comes from the scoring run, not this script"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = {g: result[g].get("pass") for g in ("A1", "A2", "B1", "C1") if g in result}
    print(json.dumps({"evaluation_split": split, "rows_joined": len(rows), "gates": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
