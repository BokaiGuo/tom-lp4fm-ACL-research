#!/usr/bin/env python3
"""P2: demonstration selection arms — does program-discriminating selection beat the alternatives?

Five arms, equal demonstration count (8), equal prompt template:

  random        eight random discovery worlds, each showing its own correct answer
  similar       eight discovery worlds whose topology matches the test world
  coverage      greedy choice maximising the number of source policies eliminated
  cf_random     three random demonstrations whose displayed answer is deliberately wrong
                (the prior-inconsistent role), i.e. counterfactual without target selection
  crt           greedy choice maximising *weighted* elimination, weights estimated from the
                model's own discovery errors (a separate split, never the test split)

Test items are validation worlds; the demonstration pool is the discovery split. No
demonstration world is ever a test world.

Usage:
  python3 scripts/acl2027_p2_demonstrations.py build --weights-from qwen3_8b_instruct
  python3 scripts/acl2027_p2_demonstrations.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p2_demonstrations.py analyze --models qwen3_8b_instruct
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORLDS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
LATTICE = REPO / "runs/acl2027_source_lattice_pilot_20261126/lattice.jsonl"
A_SCORES = REPO / "results/acl2027/mainline_exploratory_a/qwen3_8b_instruct/scores.jsonl"
OUT = REPO / "runs/acl2027_p2_demonstrations_20261211"
RESULTS = REPO / "results/acl2027/p2_demonstrations_v2_20261212"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
POLICIES = ("queried_belief", "reality", "other_agent", "first_mentioned", "last_mentioned", "majority_mention")
TOPOS = ("reality_only", "other_agent", "object", "other_agent_plus_object")
RIVAL_ROLES = ("reality", "other_agent", "first_mentioned", "last_mentioned", "majority_mention")


def policy_id(topo: str, role: str) -> str:
    return f"{topo}:{role}"
ARMS = ("random", "similar", "coverage", "cf_random", "crt")
SHOTS = 3
EVIDENCE_CLASS = "real_data_exploratory_pilot"
REPORT_TOPOLOGIES = {"other_agent", "other_agent_plus_object"}
LABEL_TOPOLOGIES = {"object", "other_agent_plus_object"}
TASK = "Answer the final question with one location phrase only."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# (M, O, D) flags; the placement sentence P is always present
CELLS = {
    "PM": (1, 0, 0),
    "PO": (0, 1, 0),
    "PD": (0, 0, 1),
    "PMO": (1, 1, 0),
    "FULL": (1, 1, 1),
}


def sentences(world: Mapping[str, Any], cell: str = "FULL") -> list[str]:
    """The world's sentences for a cell; P always present."""
    c = world["candidate_answers"]
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    M, O, D = CELLS[cell]
    out = [f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement."]
    if M:
        out.append(f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.")
    if O:
        out.append(f"{m} gave {o} a location report placing the {x} in the {c['other_agent']}; {q} did not receive that report."
                   if world["topology"] in REPORT_TOPOLOGIES else
                   f"{o}'s directory associates the {x} with the {c['other_agent']}; this is a catalogue association, not a move record.")
    if D:
        out.append(f"A detached inventory label for the {x} names the {c['object_distractor']}; the label is not evidence of the move."
                   if world["topology"] in LABEL_TOPOLOGIES else
                   f"The directory also lists the {c['object_distractor']} as a nearby storage location, not as a move observation.")
    return out


def record_text(world: Mapping[str, Any], cell: str = "FULL") -> str:
    return "\n".join(sentences(world, cell))


def policy_answers(world: Mapping[str, Any], cell: str = "FULL") -> dict[str, str]:
    """Which role each policy answers, and whether that policy is answerable in this cell."""
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    rec = record_text(world, cell).lower()
    pos = {r: rec.find(v) for r, v in c.items()}
    cnt = {r: rec.count(v) for r, v in c.items()}
    present = {r: p for r, p in pos.items() if p >= 0}
    if not present:
        return {}
    top = max(cnt.values())
    majority = [r for r in c if cnt[r] == top]
    pa = {
        "queried_belief": "queried_belief",
        "reality": "reality",
        "other_agent": "other_agent",
        "first_mentioned": min(present, key=present.get),
        "last_mentioned": max(present, key=present.get),
        "majority_mention": majority[-1] if len(majority) > 1 else majority[0],
    }
    # a policy is answerable only if the role it names actually appears in this cell
    return {h: v for h, v in pa.items() if v in present}


def demo_prompt(world: Mapping[str, Any], answer_role: str, cell: str = "FULL") -> str:
    """One demonstration. No TASK line: the instruction is stated once, at the top."""
    q = f"Question: Where does {world['queried_agent']} think the {world['target_object']} is?"
    return "\n\n".join(["CURRENT RECORD\n" + record_text(world, cell), q,
                        f"Answer: {world['candidate_answers'][answer_role]}"])


def test_prompt(world: Mapping[str, Any], demos: Sequence[str], cell: str = "FULL") -> str:
    q = f"Question: Where does {world['queried_agent']} think the {world['target_object']} is?"
    return "\n\n".join([TASK, *demos, "CURRENT RECORD\n" + record_text(world, cell), q, "Answer:"])


def elimination(world: Mapping[str, Any], answer_role: str, cell: str = "FULL") -> set[str]:
    """Policies eliminated by showing this world with this answer.

    Policies are topology-conditional: "answer this role on worlds of this topology, the belief
    location otherwise". A demonstration can therefore only eliminate policies keyed to its own
    topology, which is what makes selection non-degenerate.
    """
    pa = policy_answers(world, cell)
    topo = world["topology"]
    return {policy_id(topo, r) for r in RIVAL_ROLES if r in pa and pa[r] != answer_role}


def greedy(items, weights, k=SHOTS):
    """Greedy selection maximising weighted elimination, never showing the same world twice."""
    remaining, chosen, covered, used = list(items), [], set(), set()
    while remaining and len(chosen) < k:
        best, best_gain = None, 0.0
        for it in remaining:
            w, cell = it
            if w["world_id"] in used:
                continue
            gain = sum(weights.get(h, 0.0) for h in elimination(w, "queried_belief", cell) - covered)
            if gain > best_gain:
                best, best_gain = it, gain
        if best is None:
            break
        chosen.append(best)
        used.add(best[0]["world_id"])
        covered |= elimination(best[0], "queried_belief", best[1])
        remaining.remove(best)
    return chosen


def head(pool, k=SHOTS, topology=None, require_role=None):
    """First k (world, cell) pairs from distinct worlds.

    ``require_role`` keeps only cells whose record actually names that role, so a
    counterfactual demonstration never shows an answer that is absent from its own record.
    """
    out, used = [], set()
    for w in pool:
        if topology is not None and w["topology"] != topology:
            continue
        if w["world_id"] in used:
            continue
        cells = [c for c in CELLS
                 if require_role is None or require_role in policy_answers(w, c).values()]
        if not cells:
            continue
        out.append((w, cells[0]))
        used.add(w["world_id"])
        if len(out) == k:
            break
    return out


def estimated_weights(model_id: str, pool) -> dict[str, float]:
    """Weights over topology-conditional policies, from the model's discovery errors.

    Discovery is a split disjoint from the validation test items, so the weights are not fitted
    to the test result.
    """
    candidates = [
        REPO / f"results/acl2027/mainline_exploratory_a/{model_id}/scores.jsonl",
        REPO / f"results/acl2027/mainline_exploratory_a/{model_id}_aug/scores.jsonl",
        REPO / f"results/acl2027/mainline_exploratory_a/{model_id}_b5/scores.jsonl",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise SystemExit(f"no discovery scores for {model_id}")
    sc = {r["row_id"]: r["scores"] for r in read_jsonl(path)}
    counts = {policy_id(t, r): 0 for t in TOPOS for r in RIVAL_ROLES}
    for w in pool:
        rid = f"{w['world_id']}__fluent_prose__zero_shot__k0"
        if rid not in sc:
            continue
        win = max(ROLES, key=lambda r: sc[rid][r])
        if win == "queried_belief":
            continue
        pa = policy_answers(w, "FULL")
        for role in RIVAL_ROLES:
            if role in pa and pa[role] == win:
                counts[policy_id(w["topology"], role)] += 1
    total = sum(counts.values())
    if not total:
        raise SystemExit(f"{model_id}: no policy-confusion in discovery")
    return {k: v / total for k, v in counts.items()}


def build(weights_from: str) -> dict[str, Any]:
    worlds = read_jsonl(WORLDS)
    pool = [w for w in worlds if w["split"] == "discovery"]
    tests = [w for w in worlds if w["split"] == "validation"]
    weights = estimated_weights(weights_from, pool)
    items = [(w, c) for w in pool for c in CELLS]
    rows = []
    for tw in tests:
        for arm in ARMS:
            if arm == "random":
                picks, shown = head(pool), "queried_belief"
            elif arm == "similar":
                picks, shown = head(pool, topology=tw["topology"]), "queried_belief"
            elif arm == "coverage":
                picks, shown = greedy(items, {policy_id(t, r): 1.0 for t in TOPOS for r in RIVAL_ROLES}), "queried_belief"
            elif arm == "cf_random":
                picks, shown = head(pool, require_role="reality"), "reality"
            else:
                picks, shown = greedy(items, weights), "queried_belief"
            if len(picks) < SHOTS:
                raise SystemExit(f"{tw['world_id']}/{arm}: only {len(picks)} demonstrations available")
            if len({w['world_id'] for w, _ in picks}) != len(picks):
                raise SystemExit(f"{tw['world_id']}/{arm}: repeated world in demonstrations")
            for w, c in picks:
                if w['candidate_answers'][shown].lower() not in record_text(w, c).lower():
                    raise SystemExit(f"{w['world_id']}/{arm}: shown answer not in record")
            demos = [demo_prompt(w, shown, cell) for (w, cell) in picks]
            prompt = test_prompt(tw, demos)
            rows.append({"row_id": f"{tw['world_id']}__{arm}", "world_id": tw["world_id"],
                         "split": "validation", "arm": arm, "prompt": prompt,
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "candidate_answers": dict(tw["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "test_worlds": len(tests), "arms": list(ARMS), "shots": SHOTS,
                "cells": list(CELLS),
                "weights": {k: round(v, 3) for k, v in weights.items()},
                "weights_from": weights_from,
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p2_demonstrations_prereg_20261211.md",
                "probe_sha256": hashlib.sha256((OUT / "probe.jsonl").read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def score(model_id: str) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_exploratory_panel import panel_entry
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.acl2027_resumable_scoring import ChunkedOutput, preflight_longest, run_chunked
    from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch

    rows = read_jsonl(OUT / "probe.jsonl")
    out = RESULTS / model_id
    entry = panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    output = ChunkedOutput(out, {"probe_sha256": P.sha256(OUT / "probe.jsonl"), "model": model_id,
                                 "revision": entry["revision"], "evidence_class": EVIDENCE_CLASS},
                           [r["row_id"] for r in rows], 100, resume=True)
    others = other_gpu_users()
    fraction = {**P.DEFAULT_GPU_MEMORY_FRACTION, "qwen3_8b_instruct": 0.85}.get(model_id, 0.97)
    model, tok = P.load_model(Path(files["path"]), fraction, 24, out / "offload")

    def score_row(r: Mapping[str, Any]) -> dict[str, Any]:
        s, _, _, n = score_candidate_batch(model, tok, [{**r, "cell_id": r["row_id"]}])
        return {"row_id": r["row_id"], "scores": s[0], "prompt_token_count": n[0]}

    with torch.inference_mode():
        preflight_longest([r for r in rows if r["row_id"] in set(output.remaining())], tok, score_row)
        scored = run_chunked(output, rows, score_row)
    report = {"model": model_id, "rows_scored": len(scored), "evidence_class": EVIDENCE_CLASS,
              "claim_eligible": False, "other_gpu_users_at_load": others, "gpu_memory_fraction": fraction}
    (out / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze(models: Sequence[str]) -> dict[str, Any]:
    bank = {r["row_id"]: r for r in read_jsonl(OUT / "probe.jsonl")}
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}
    for m in models:
        path = RESULTS / m / "scores.jsonl"
        if not path.is_file():
            out[m] = {"status": "not scored"}
            continue
        per: dict[str, Any] = {}
        for r in read_jsonl(path):
            b = bank[r["row_id"]]
            winner = max(ROLES, key=lambda c: r["scores"][c])
            v = per.setdefault(b["arm"], {"n": 0, "correct": 0, "tokens": []})
            v["n"] += 1
            v["correct"] += winner == "queried_belief"
            v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["accuracy"] = round(v["correct"] / v["n"], 3)
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["correct"], v["tokens"]
        out[m] = per
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--weights-from", default="qwen3_8b_instruct")
    s = sub.add_parser("score")
    s.add_argument("--model-analysis-id", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    if args.cmd == "build":
        print(json.dumps(build(args.weights_from), indent=2))
    elif args.cmd == "score":
        print(json.dumps(score(args.model_analysis_id), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
