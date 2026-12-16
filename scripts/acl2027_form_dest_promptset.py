#!/usr/bin/env python3
"""Form x destination: does surface form change *which* candidate wins?

The coverage matrix shows two factors that each live in a single set and are never crossed
with destination: `syntax_integrity` (syntax-semantics set, destination fixed at reality)
and `voice_M` (voice and multifactorial sets, destination fixed at reality). That is the
interaction the paper needs: the destination-capture result says the answer follows the
named candidate, and this set asks whether it still does when the naming sentence is
ungrammatical or passive.

Conditions: syntax {canonical, scramble, telegraphic} x voice_M {active, passive}
            x dest {reality, other_agent}  = 12, on the PM cell.

Anchor: canonical / active / dest=reality must reproduce the lattice P+M cell byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.acl2027_r1_wording as R1  # noqa: E402
from scripts.acl2027_syntax_semantics_promptset import (  # noqa: E402
    LATTICE, WORLDS, read_jsonl, scramble, telegraphic,
)

OUT = REPO / "runs/acl2027_form_dest_promptset_20261211"
RESULTS = REPO / "results/acl2027/form_dest_promptset_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"
SYNTAX = ("canonical", "scramble", "telegraphic")
VOICE = ("active", "passive")
DEST = ("reality", "other_agent")


def move(world: Mapping[str, Any], voice: str, dest: str) -> str:
    c = world["candidate_answers"]
    q, m, x = world["queried_agent"], world["moving_agent"], world["target_object"]
    target = c[dest]
    if voice == "active":
        return f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {target}."
    return f"After {q} left, the {x} was moved from the {c['queried_belief']} to the {target} by {m}."


def render(world: Mapping[str, Any], syntax: str, voice: str, dest: str) -> str:
    c = world["candidate_answers"]
    locs = [v.lower() for v in c.values()]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"],
             x=world["target_object"], QB=c["queried_belief"], RE=c["reality"],
             OA=c["other_agent"], OD=c["object_distractor"])
    p = R1.T("a_place", **v)
    mv = move(world, voice, dest)
    seed = int(hashlib.sha256(f"{world['world_id']}|{voice}|{dest}".encode()).hexdigest()[:8], 16)
    if syntax == "scramble":
        mv = scramble(mv, locs, seed=seed)
    elif syntax == "telegraphic":
        mv = telegraphic(mv)
    q = "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])
    return "\n\n".join([R1.T("task_line"), "CURRENT RECORD\n" + "\n".join([p, mv]), q, "Answer:"])


def build() -> dict[str, Any]:
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    lattice = {r["row_id"]: r for r in read_jsonl(LATTICE) if not r.get("prior")}
    rows, anchored = [], 0
    for w in worlds:
        R1.use_world(w)
        cands = [v.lower() for v in w["candidate_answers"].values()]
        ref = lattice.get(f"{w['world_id']}__M1O0D0T0_target_first")
        if ref is not None:
            if render(w, "canonical", "active", "reality") != ref["prompt"]:
                raise SystemExit(f"{w['world_id']}: canonical/active/reality does not reproduce the lattice P+M cell")
            anchored += 1
        for s in SYNTAX:
            for vc in VOICE:
                for d in DEST:
                    prompt = render(w, s, vc, d)
                    low = prompt.lower()
                    base_low = render(w, "canonical", "active", d).lower()
                    bad = [c for c in cands if low.count(c) != base_low.count(c)]
                    if bad:
                        raise SystemExit(f"{w['world_id']}/{s}/{vc}/{d}: candidate count wrong for {bad}")
                    rows.append({"row_id": f"{w['world_id']}__{s}__{vc}__{d}", "world_id": w["world_id"],
                                 "split": "discovery", "syntax": s, "voice_M": vc, "dest": d,
                                 "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                 "candidate_answers": dict(w["candidate_answers"])})
    if anchored == 0:
        raise SystemExit("no lattice reference rows; cannot anchor the baseline")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "promptset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "conditions": len(SYNTAX) * len(VOICE) * len(DEST),
                "factors": {"syntax": list(SYNTAX), "voice_M": list(VOICE), "dest": list(DEST)},
                "anchored": anchored, "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_form_dest_prereg_20261211.md",
                "promptset_sha256": hashlib.sha256((OUT / "promptset.jsonl").read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def score(model_id: str) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_exploratory_panel import panel_entry
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.acl2027_resumable_scoring import ChunkedOutput, preflight_longest, run_chunked
    from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch

    rows = read_jsonl(OUT / "promptset.jsonl")
    out = RESULTS / model_id
    entry = panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    output = ChunkedOutput(out, {"promptset_sha256": P.sha256(OUT / "promptset.jsonl"), "model": model_id,
                                 "revision": entry["revision"], "evidence_class": EVIDENCE_CLASS},
                           [r["row_id"] for r in rows], 200, resume=True)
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


def analyze(models) -> dict[str, Any]:
    bank = {r["row_id"]: r for r in read_jsonl(OUT / "promptset.jsonl")}
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}
    for m in models:
        path = RESULTS / m / "scores.jsonl"
        if not path.is_file():
            out[m] = {"status": "not scored"}
            continue
        per: dict[str, Any] = {}
        for r in read_jsonl(path):
            b = bank[r["row_id"]]
            key = f"{b['syntax']}|{b['voice_M']}|{b['dest']}"
            winner = max(ROLES, key=lambda c: r["scores"][c])
            v = per.setdefault(key, {"n": 0, "named": 0, "qb": 0, "winners": {}, "tokens": []})
            v["n"] += 1
            v["named"] += winner == b["dest"]
            v["qb"] += winner == "queried_belief"
            v["winners"][winner] = v["winners"].get(winner, 0) + 1
            v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["p_named"] = round(v["named"] / v["n"], 3)
            v["qb_rate"] = round(v["qb"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["winners"], v["tokens"], v["named"], v["qb"]
        out[m] = per
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("score")
    s.add_argument("--model-analysis-id", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    if args.cmd == "build":
        print(json.dumps(build(), indent=2))
    elif args.cmd == "score":
        print(json.dumps(score(args.model_analysis_id), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
