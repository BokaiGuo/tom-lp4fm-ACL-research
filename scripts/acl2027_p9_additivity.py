#!/usr/bin/env python3
"""P9: is candidate mass one quantity? additivity of moves, competitors and length.

Three manipulations now move the answer in the same direction:

  extra move-named location   P3b   ≈0.09 per location
  extra competitor sentence   P7    ≈0.30 per sentence
  extra neutral text          P8    ≈0.21 per 28 tokens

If they are three routes to one underlying variable, their effects should add: the accuracy in a
cell should depend on the total amount of added material, not on which factor produced it. If they
interact, they are separate mechanisms and the "candidate mass" account is wrong.

This set crosses all three at two levels each, plus access:

  moves       1 (placement + one move)  |  2 (placement + two moves; L1 becomes superseded)
  competitor  none                      |  a directory association naming a fourth location
  length      short                     |  the same record plus one trailing neutral clause
  access      not_observed              |  observed       (correct role depends on both access and moves)

Conditions: 2 x 2 x 2 x 2 = 16, 120 worlds, 1920 rows per model.

Correct answer: `queried_belief` (L0) when the agent did not observe; the current location
(L1 after one move, L2 after two) when it did.

Usage:
  python3 scripts/acl2027_p9_additivity.py build
  python3 scripts/acl2027_p9_additivity.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p9_additivity.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p9_additivity_20261215"
RESULTS = REPO / "results/acl2027/p9_additivity_20261215"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ACCESS = ("not_observed", "observed")
MOVES = (1, 2)
COMPETITOR = ("none", "directory")
LENGTH = ("short", "long")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"
CHAIN = ("queried_belief", "reality", "other_agent", "object_distractor")
TRAILER = " The office logged the entry the same morning and countersigned it before the building closed."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def current_role(moves: int, access: str) -> str:
    """The licensed source."""
    if access == "not_observed":
        return CHAIN[0]
    return CHAIN[moves]


def sentences(world: Mapping[str, Any], access: str, moves: int, competitor: str, length: str) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    L = [c[k] for k in CHAIN]
    out = [f"{q} placed the {x} in the {L[0]} while {o} observed the placement.",
           f"After {q} left, {m} moved the {x} from the {L[0]} to the {L[1]}."]
    if moves == 2:
        out.append(f"Later, {m} moved the {x} again, from the {L[1]} to the {L[2]}.")
    out.append(f"{q} watched the move happen." if access == "observed"
               else f"{q} did not observe the move.")
    if competitor == "directory":
        out.append(f"{o}'s directory associates the {x} with the {L[3]}; this is a catalogue association, not a move record.")
    if length == "long":
        out[-1] = out[-1] + TRAILER
    return out


def render(world: Mapping[str, Any], access: str, moves: int, competitor: str, length: str) -> str:
    q, x = world["queried_agent"], world["target_object"]
    body = "\n".join(sentences(world, access, moves, competitor, length))
    return "\n\n".join([TASK, "CURRENT RECORD\n" + body,
                        f"Question: Where does {q} think the {x} is?", "Answer:"])


def build() -> dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/gbk/runs/acl2027_extended_panel_20261209/Qwen3-8B",
                                        local_files_only=True, use_fast=True, trust_remote_code=True)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows, lens = [], {}
    for w in worlds:
        c = {k: v.lower() for k, v in w["candidate_answers"].items()}
        for access in ACCESS:
            for moves in MOVES:
                for comp in COMPETITOR:
                    for length in LENGTH:
                        prompt = render(w, access, moves, comp, length)
                        low = prompt.lower()
                        for role in ("queried_belief", "reality"):
                            if low.count(c[role]) < 1:
                                raise SystemExit(f"{w['world_id']}/{access}/{moves}/{comp}/{length}: missing {role}")
                        if comp == "none" and c["object_distractor"] in low:
                            raise SystemExit(f"{w['world_id']}/{access}/{moves}/none/{length}: directory leaked")
                        if comp == "directory" and c["object_distractor"] not in low:
                            raise SystemExit(f"{w['world_id']}/{access}/{moves}/directory/{length}: competitor absent")
                        if moves == 1 and c["other_agent"] in low and comp == "none":
                            raise SystemExit(f"{w['world_id']}/{access}/1/none: L2 leaked")
                        n = len(tok.encode(prompt, add_special_tokens=False))
                        lens.setdefault(f"{moves}|{comp}|{length}", []).append(n)
                        rows.append({"row_id": f"{w['world_id']}__{access}__m{moves}__{comp}__{length}",
                                     "world_id": w["world_id"], "split": "discovery",
                                     "access": access, "moves": moves, "competitor": comp,
                                     "length": length, "correct_role": current_role(moves, access),
                                     "prompt": prompt,
                                     "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                     "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": len(ACCESS) * len(MOVES) * len(COMPETITOR) * len(LENGTH),
                "access": list(ACCESS), "moves": list(MOVES),
                "competitor": list(COMPETITOR), "length": list(LENGTH),
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "note": "three manipulations crossed; additivity of their effects is the test",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p9_additivity_prereg_20261215.md",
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
            win = max(ROLES, key=lambda c: r["scores"][c])
            key = f"{b['access']}|m{b['moves']}|{b['competitor']}|{b['length']}"
            v = per.setdefault(key, {"n": 0, "correct": 0, "w": {}, "tok": []})
            v["n"] += 1
            v["correct"] += win == b["correct_role"]
            v["w"][win] = v["w"].get(win, 0) + 1
            v["tok"].append(r["prompt_token_count"])
        for v in per.values():
            v["accuracy"] = round(v["correct"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["w"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tok"]) / len(v["tok"]), 1)
            del v["correct"], v["w"], v["tok"]
        # main effects and interactions on the 2x2x2 cube, per access direction
        effects: dict[str, Any] = {}
        for access in ACCESS:
            g = lambda mv, cp, ln: per[f"{access}|m{mv}|{cp}|{ln}"]["accuracy"]
            base = g(1, "none", "short")
            main = {
                "moves": round((g(2, "none", "short") + g(2, "directory", "short")
                                + g(2, "none", "long") + g(2, "directory", "long")) / 4
                               - (g(1, "none", "short") + g(1, "directory", "short")
                                  + g(1, "none", "long") + g(1, "directory", "long")) / 4, 3),
                "competitor": round((g(1, "directory", "short") + g(2, "directory", "short")
                                     + g(1, "directory", "long") + g(2, "directory", "long")) / 4
                                    - (g(1, "none", "short") + g(2, "none", "short")
                                       + g(1, "none", "long") + g(2, "none", "long")) / 4, 3),
                "length": round((g(1, "none", "long") + g(2, "none", "long")
                                 + g(1, "directory", "long") + g(2, "directory", "long")) / 4
                                - (g(1, "none", "short") + g(2, "none", "short")
                                   + g(1, "directory", "short") + g(2, "directory", "short")) / 4, 3),
            }
            pred = base + main["moves"] + main["competitor"] + main["length"]
            cells = {}
            for mv in MOVES:
                for cp in COMPETITOR:
                    for ln in LENGTH:
                        actual = g(mv, cp, ln)
                        p = base + (main["moves"] if mv == 2 else 0) + \
                            (main["competitor"] if cp == "directory" else 0) + \
                            (main["length"] if ln == "long" else 0)
                        cells[f"m{mv}|{cp}|{ln}"] = {"actual": actual, "additive_pred": round(p, 3),
                                                     "residual": round(actual - p, 3)}
            # does the whole cube collapse onto one token scale?
            pts = [(per[f"{access}|m{mv}|{cp}|{ln}"]["mean_prompt_tokens"],
                    per[f"{access}|m{mv}|{cp}|{ln}"]["accuracy"])
                   for mv in MOVES for cp in COMPETITOR for ln in LENGTH]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            sxy = sum((x - mx) * (y - my) for x, y in pts)
            syy = sum((y - my) ** 2 for y in ys)
            slope = sxy / sxx if sxx else 0.0
            r2 = (sxy ** 2) / (sxx * syy) if sxx and syy else 0.0
            effects[access] = {"base": base, "main_effects": main,
                               "triple_interaction_pred": round(pred, 3), "cells": cells,
                               "token_fit": {"slope_per_token": round(slope, 5), "r2": round(r2, 3),
                                             "token_range": [round(min(xs), 1), round(max(xs), 1)],
                                             "accuracy_range": [round(min(ys), 3), round(max(ys), 3)]}}
        out[m] = {"conditions": per, "effects": effects}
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
