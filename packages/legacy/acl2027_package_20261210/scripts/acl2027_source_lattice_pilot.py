#!/usr/bin/env python3
"""Source-ablation lattice pilot (exploratory, never claim-eligible).

Protocol: ``docs/research/acl2027_source_lattice_pilot_protocol_20261126.md``.

``build``   renders, for every discovery world, the fluent-prose record with
            each subset of the move (M), other-source (O), object-source (D),
            and access-tail (T) sentences, in both orders when a rival is
            present, plus one no-record prior prompt (29 prompts per world).
            The placement sentence is always present. Full cells are checked
            byte for byte against the mainline zero-shot prompts.
``score``   scores all four candidates in every prompt with the mainline
            suffix contract (raw prompt, microbatch 1); resumable.
``analyze`` computes the pre-specified main, simple, and crossover effects with
            world-cluster bootstrap CIs and applies the protocol's decision rule.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import acl2027_r1_wording as R1  # noqa: E402
from scripts.build_acl2027_behavioral_mainline_banks import (  # noqa: E402
    REPORT_TOPOLOGIES,
    question,
    record_lines,
    task_line,
)

WORLDS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
MAINLINE_A = REPO / "runs/acl2027_behavioral_mainline_banks_draft_20261122/experiment_a_banks.jsonl"
OUT = REPO / "runs/acl2027_source_lattice_pilot_20261126"
RESULTS = REPO / "results/acl2027/source_lattice_pilot_20261126"
SPLIT = "discovery"


def use_split(split: str) -> None:
    """Point every path at ``split``; discovery keeps the original paths."""
    global SPLIT, OUT, RESULTS
    SPLIT = split
    if split != "discovery":
        OUT = OUT / split
        RESULTS = RESULTS / split
FACTORS = ("M", "O", "D", "T")
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
BOOTSTRAP = 2000
SEED = 20261126
EVIDENCE_CLASS = "real_data_exploratory_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sentences(world: Mapping[str, Any]) -> dict[str, str]:
    """The five prose sentences of ``world``, keyed by role, as rendered by the mainline builder."""
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"], x=world["target_object"],
             QB=c["queried_belief"], RE=c["reality"], OA=c["other_agent"], OD=c["object_distractor"])
    report = world["topology"] in REPORT_TOPOLOGIES
    label = world["topology"] in {"object", "other_agent_plus_object"}
    return {"P": R1.T("a_place", **v), "M": R1.T("a_move", **v),
            "O": R1.T("a_report" if report else "a_directory", **v),
            "D": R1.T("a_label" if label else "a_nearby", **v), "T": R1.T("a_tail", **v)}


def render(world: Mapping[str, Any], present: Mapping[str, int] | None, order: str) -> str:
    q = question(world)
    if present is None:
        return "\n\n".join([task_line(), q, "Answer:"])
    s = sentences(world)
    target = [s["P"]] + ([s["M"]] if present["M"] else [])
    rival = [s[k] for k in ("O", "D") if present[k]]
    body = target + rival if order == "target_first" else rival + target
    lines = body + ([s["T"]] if present["T"] else [])
    return "\n\n".join([task_line(), "CURRENT RECORD\n" + "\n".join(lines), q, "Answer:"])


def build() -> dict[str, Any]:
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == SPLIT]
    zero = {(r["world_id"], r["record_order"]): r["prompt"] for r in read_jsonl(MAINLINE_A)
            if r.get("bank_type") == "zero_shot" and r["representation"] == "fluent_prose"}
    rows, checked = [], 0
    for w in worlds:
        R1.use_world(w)
        # Renderer identity: full cells must equal the mainline record and zero-shot prompt.
        for order in ("target_first", "rival_first"):
            full = render(w, dict.fromkeys(FACTORS, 1), order)
            assert full.split("CURRENT RECORD\n")[1].split("\n\n")[0].splitlines() == record_lines(w, "fluent_prose", order)
            if (w["world_id"], order) in zero:
                assert full == zero[(w["world_id"], order)], f"{w['world_id']} {order}: differs from mainline zero-shot"
                checked += 1
        cells = [(None, "none")]
        for bits in itertools.product((0, 1), repeat=len(FACTORS)):
            present = dict(zip(FACTORS, bits))
            orders = ("target_first", "rival_first") if present["O"] or present["D"] else ("target_first",)
            cells += [(present, o) for o in orders]
        for present, order in cells:
            tag = "prior" if present is None else "".join(f"{k}{present[k]}" for k in FACTORS) + f"_{order}"
            prompt = render(w, present, order)
            rows.append({"row_id": f"{w['world_id']}__{tag}", "world_id": w["world_id"], "split": SPLIT,
                         "topology": w["topology"], "prior": present is None,
                         **({k: present[k] for k in FACTORS} if present else {}), "order": order,
                         "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "candidate_answers": dict(w["candidate_answers"])})
    if not checked:
        raise SystemExit("no mainline zero-shot prompt matched; renderer identity unverified")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lattice.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "prompts_per_world": len(rows) // len(worlds),
                "full_cells_matching_mainline_zero_shot": checked, "evidence_class": EVIDENCE_CLASS,
                "claim_eligible": False, "lattice_sha256": hashlib.sha256((OUT / "lattice.jsonl").read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def oracle_questions(world: Mapping[str, Any]) -> dict[str, str]:
    """Extraction questions over the full record, one per source, keyed by the role that answers it."""
    q, o, m, x = (world[k] for k in ("queried_agent", "other_agent", "moving_agent", "target_object"))
    report = world["topology"] in REPORT_TOPOLOGIES
    label = world["topology"] in {"object", "other_agent_plus_object"}
    return {
        "queried_belief": f"Question: Where did {q} place the {x}?",
        "reality": f"Question: Where is the {x} now?",
        "other_agent": (f"Question: Which location did {m}'s report to {o} name for the {x}?" if report
                        else f"Question: Which location does {o}'s directory associate with the {x}?"),
        "object_distractor": ("Question: Which location does the inventory label name?" if label
                              else "Question: Which location does the directory list as nearby storage?"),
    }


def build_oracle() -> dict[str, Any]:
    """Full-record prompts (both orders) with each extraction question in place of the belief question."""
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == SPLIT]
    rows = []
    for w in worlds:
        R1.use_world(w)
        for order in ("target_first", "rival_first"):
            full = render(w, dict.fromkeys(FACTORS, 1), order)
            head = full.rsplit("\n\n", 2)[0]  # task line + record, without the belief question
            for role, qtext in oracle_questions(w).items():
                prompt = "\n\n".join([head, qtext, "Answer:"])
                rows.append({"row_id": f"{w['world_id']}__oracle_{role}_{order}", "world_id": w["world_id"],
                             "split": SPLIT, "topology": w["topology"], "order": order, "asks": role,
                             "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oracle.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return {"rows": len(rows), "worlds": len(worlds), "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
            "oracle_sha256": hashlib.sha256((OUT / "oracle.jsonl").read_bytes()).hexdigest()}


def score(model_id: str, limit: int | None, bank: str = "lattice") -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.acl2027_resumable_scoring import ChunkedOutput, preflight_longest, run_chunked
    from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch

    rows = read_jsonl(OUT / f"{bank}.jsonl")[:limit]
    out = RESULTS / model_id if bank == "lattice" else RESULTS / bank / model_id
    entry = P.panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    output = ChunkedOutput(out, {f"{bank}_sha256": P.sha256(OUT / f"{bank}.jsonl"), "model": model_id,
                                 "revision": entry["revision"], "evidence_class": EVIDENCE_CLASS},
                           [r["row_id"] for r in rows], 200, resume=True)
    others = other_gpu_users()
    fraction = P.DEFAULT_GPU_MEMORY_FRACTION.get(model_id, 0.97)
    model, tok = P.load_model(Path(files["path"]), fraction, 24, out / "offload")
    started = time.time()

    def score_row(r: Mapping[str, Any]) -> dict[str, Any]:
        s, _, _, n = score_candidate_batch(model, tok, [{**r, "cell_id": r["row_id"]}])
        return {"row_id": r["row_id"], "scores": s[0], "prompt_token_count": n[0]}

    with torch.inference_mode():
        preflight_longest([r for r in rows if r["row_id"] in set(output.remaining())], tok, score_row)
        scored = run_chunked(output, rows, score_row)
    report = {"model": model_id, "revision": entry["revision"], "rows_scored": len(scored),
              "evidence_class": EVIDENCE_CLASS, "claim_eligible": False, "other_gpu_users_at_load": others,
              "gpu_memory_fraction": fraction, "seconds_this_run": round(time.time() - started, 1),
              "scoring_contract": "joint_prompt_space_candidate_suffix_v2; raw prompt; microbatch 1; no chat template"}
    (out / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ------------------------------------------------------------------ analysis


def margins(s: Mapping[str, float]) -> dict[str, float]:
    best_rival = max(s[c] for c in ROLES if c != "queried_belief")
    return {"m": s["queried_belief"] - best_rival, "d": s["queried_belief"] - s["reality"],
            **{f"s_{c}": s[c] for c in ROLES}}


def load_joined(model_id: str) -> list[dict[str, Any]]:
    bank = {r["row_id"]: r for r in read_jsonl(OUT / "lattice.jsonl")}
    out = []
    for sc in read_jsonl(RESULTS / model_id / "scores.jsonl"):
        r = bank[sc["row_id"]]
        out.append({**r, **margins(sc["scores"]), "winner": max(ROLES, key=lambda c: sc["scores"][c])})
    return out


def world_effect(rows: Sequence[Mapping[str, Any]], factor: str, qty: str,
                 where: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Per world: mean(qty | factor=1) - mean(qty | factor=0), over cells matching ``where``.

    Only target_first cells enter, so the four factors form a balanced 2^4 design; rows without a
    rival exist only in target_first, and pooling both orders would leak the order effect into O and D.
    """
    cell: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["prior"] or r["order"] != "target_first" or any(r.get(k) != v for k, v in (where or {}).items()):
            continue
        cell[r["world_id"]][r[factor]].append(r[qty])
    return {w: float(np.mean(v[1]) - np.mean(v[0])) for w, v in cell.items() if v[0] and v[1]}


def boot(per_world: Mapping[str, float], other: Mapping[str, float] | None = None) -> dict[str, Any]:
    """World-cluster bootstrap of the mean (or of the mean difference against ``other``, same worlds)."""
    ws = sorted(per_world if other is None else set(per_world) & set(other))
    vals = np.array([per_world[w] - (other[w] if other else 0.0) for w in ws])
    rng = random.Random(SEED)
    idx = [[rng.randrange(len(ws)) for _ in ws] for _ in range(BOOTSTRAP)]
    means = np.sort([vals[i].mean() for i in idx])
    lo, hi = float(means[int(0.025 * (BOOTSTRAP - 1))]), float(means[int(0.975 * (BOOTSTRAP - 1))])
    return {"estimate": float(vals.mean()), "ci95": [lo, hi], "excludes_0": bool(lo > 0 or hi < 0), "worlds": len(ws)}


def analyze_model(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"main": {}, "simple": {}, "crossovers": [], "descriptive": {}}
    for f in FACTORS:
        for q in ("m", "d", *(f"s_{c}" for c in ROLES)):
            out["main"][f"{f}:{q}"] = boot(world_effect(rows, f, q))
    for f, g in itertools.permutations(FACTORS, 2):
        lv = {v: boot(world_effect(rows, f, "m", {g: v})) for v in (0, 1)}
        out["simple"][f"{f}|{g}"] = lv
        a, b = lv[0], lv[1]
        if a["excludes_0"] and b["excludes_0"] and np.sign(a["estimate"]) != np.sign(b["estimate"]):
            out["crossovers"].append(f"{f}|{g}")
    full = [r for r in rows if not r["prior"] and all(r[k] == 1 for k in FACTORS)]
    out["descriptive"] = {
        "full_cell_winner_rates": {c: float(np.mean([r["winner"] == c for r in full])) for c in ROLES},
        "prior_winner_rates": {c: float(np.mean([r["winner"] == c for r in rows if r["prior"]])) for c in ROLES},
        "order_effect_on_m_given_rivals": boot({w: v for w, v in _order_effect(rows).items()}),
    }
    out["rule"] = {"spillover": any(out["main"][f"{f}:d"]["excludes_0"] for f in ("O", "D")),
                   "crossover": bool(out["crossovers"])}
    return out


def _order_effect(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    cell: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not r["prior"] and (r["O"] or r["D"]):
            cell[r["world_id"]][r["order"]].append(r["m"])
    return {w: float(np.mean(v["rival_first"]) - np.mean(v["target_first"])) for w, v in cell.items()}


def oracle_analysis(models: Sequence[str]) -> dict[str, Any]:
    """Extraction versus arbitration, per (world, order) on the full record.

    extraction_ok: every source question's winner is the source it asks about.
    Belief-question outcome comes from the lattice full cell (M1O1D1T1) in the same order.
    Classes: success; arbitration_failure (extraction_ok, belief winner != queried_belief);
    extraction_failure (some source question wrong). Rates use world-cluster bootstrap CIs.
    """
    bank = {r["row_id"]: r for r in read_jsonl(OUT / "oracle.jsonl")}
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}
    for model in models:
        ext: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        for sc in read_jsonl(RESULTS / "oracle" / model / "scores.jsonl"):
            r = bank[sc["row_id"]]
            ext[(r["world_id"], r["order"])][r["asks"]] = max(ROLES, key=lambda c: sc["scores"][c])
        belief = {(r["world_id"], r["order"]): r["winner"] for r in load_joined(model)
                  if not r["prior"] and all(r[k] == 1 for k in FACTORS)}
        units = []
        for key, wins in ext.items():
            ok = all(wins[role] == role for role in ROLES)
            b = belief[key]
            cls = "success" if ok and b == "queried_belief" else "arbitration_failure" if ok else "extraction_failure"
            units.append({"world_id": key[0], "order": key[1], "class": cls, "belief_winner": b,
                          "extraction_wrong": [role for role in ROLES if wins[role] != role]})
        per_world = lambda pred: {w: float(np.mean([pred(u) for u in units if u["world_id"] == w]))  # noqa: E731
                                  for w in {u["world_id"] for u in units}}
        res = {cls: boot(per_world(lambda u, c=cls: u["class"] == c))
               for cls in ("success", "arbitration_failure", "extraction_failure")}
        res["extraction_accuracy_by_source"] = {
            role: float(np.mean([role not in u["extraction_wrong"] for u in units])) for role in ROLES}
        arb = [u for u in units if u["class"] == "arbitration_failure"]
        res["arbitration_failure_winner"] = {c: sum(u["belief_winner"] == c for u in arb) for c in ROLES}
        res["units"] = len(units)
        out[model] = res
    (RESULTS / "oracle_analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def interactions(models: Sequence[str]) -> dict[str, Any]:
    """POST HOC. Additivity on each candidate's own score instead of on the max-rival margin ``m``.

    ``m`` takes a max over rivals, so it shows crossovers even when every candidate score is additive.
    For each candidate c and factor pair (f, g): the 2x2 interaction contrast of s_c (target_first cells,
    averaged over the other factors), and whether f's simple effect on s_c reverses sign across g with
    both CIs excluding 0.
    """
    out: dict[str, Any] = {"post_hoc": True, "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                           "reason": "the protocol's crossover criterion on m is confounded by its max operator"}
    for model in models:
        rows = load_joined(model)
        res: dict[str, Any] = {}
        for c in ROLES:
            q = f"s_{c}"
            largest_main = max(abs(boot(world_effect(rows, f, q))["estimate"]) for f in FACTORS)
            for f, g in itertools.combinations(FACTORS, 2):
                e1, e0 = world_effect(rows, f, q, {g: 1}), world_effect(rows, f, q, {g: 0})
                inter = boot(e1, e0)
                s0, s1 = boot(e0), boot(e1)
                res[f"{c}:{f}x{g}"] = {
                    "interaction": inter, "ratio_to_largest_main": abs(inter["estimate"]) / largest_main,
                    "simple_at_g0": s0, "simple_at_g1": s1,
                    "sign_reversal": bool(s0["excludes_0"] and s1["excludes_0"]
                    and np.sign(s0["estimate"]) != np.sign(s1["estimate"]))}
        out[model] = {"effects": res,
                      "sign_reversals": [k for k, v in res.items() if v["sign_reversal"]],
                      "max_interaction_ratio": max(v["ratio_to_largest_main"] for v in res.values())}
    (RESULTS / "interactions_post_hoc.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def analyze(models: Sequence[str]) -> dict[str, Any]:
    joined = {m: load_joined(m) for m in models}
    per = {m: analyze_model(rows) for m, rows in joined.items()}
    result: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False, "models": per,
                              "protocol": "docs/research/acl2027_source_lattice_pilot_protocol_20261126.md"}
    if len(models) >= 2:
        a, b = models[0], models[1]
        diffs = {}
        for f in FACTORS:
            for q in ("m", "d"):
                diffs[f"{f}:{q}"] = boot(world_effect(joined[a], f, q), world_effect(joined[b], f, q))
        result["profile_difference"] = {"pair": [a, b], "effects": diffs,
                                        "any_excludes_0": any(v["excludes_0"] for v in diffs.values())}
        each = [per[m]["rule"]["spillover"] or per[m]["rule"]["crossover"] for m in (a, b)]
        result["decision"] = ("go" if all(each) and result["profile_difference"]["any_excludes_0"]
                              else "stop" if not any(each) else "mixed")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("build-oracle")
    s = sub.add_parser("score")
    s.add_argument("--model-analysis-id", required=True)
    s.add_argument("--limit", type=int)
    s.add_argument("--bank", choices=("lattice", "oracle"), default="lattice")
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    i = sub.add_parser("interactions")
    i.add_argument("--models", nargs="+", required=True)
    o = sub.add_parser("oracle-analysis")
    o.add_argument("--models", nargs="+", required=True)
    p.add_argument("--split", choices=("discovery", "validation", "locked_test"), default="discovery")
    args = p.parse_args()
    use_split(args.split)
    if args.cmd == "build":
        res = build()
    elif args.cmd == "build-oracle":
        res = build_oracle()
    elif args.cmd == "score":
        res = score(args.model_analysis_id, args.limit, args.bank)
    elif args.cmd == "oracle-analysis":
        full = oracle_analysis(args.models)
        res = {m: {k: (v["estimate"], v["ci95"]) if isinstance(v, dict) and "estimate" in v else v
                   for k, v in full[m].items()} for m in args.models}
    elif args.cmd == "interactions":
        full = interactions(args.models)
        res = {m: {"sign_reversals": full[m]["sign_reversals"],
                   "max_interaction_ratio": round(full[m]["max_interaction_ratio"], 3)} for m in args.models}
    else:
        res = analyze(args.models)
        res = {"decision": res.get("decision"), **{m: v["rule"] for m, v in res["models"].items()}}
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
