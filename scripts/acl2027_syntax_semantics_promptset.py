#!/usr/bin/env python3
"""Syntax–semantics prompt set: break grammar while keeping content, or keep grammar and drop content.

Protocol: ``docs/research/acl2027_syntax_semantics_prereg_20261211.md``.

Conditions (same world, same four candidates, only the record changes):
  canonical    the lattice sentences
  scramble     constituent-level shuffle of the move sentence; location phrases stay atomic
  telegraphic  function words dropped from both sentences; location phrases intact
  agreement    morphology broken only (verb agreement), everything else intact
  nonsense     grammatical sentences that assert no placement and no move, no candidate named
  irrelevant   grammatical, token-matched sentences on an unrelated topic

Cells: PM (placement + move) and FULL.

Guards asserted at build time:
  * canonical x PM reproduces the lattice M1O0D0T0_target_first prompt byte for byte;
  * scramble / telegraphic / agreement contain each candidate string exactly once per cell;
  * nonsense / irrelevant contain none of them;
  * nonsense and irrelevant are within 10% of canonical in token count (reported, not asserted).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.acl2027_r1_wording as R1  # noqa: E402

WORLDS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
LATTICE = REPO / "runs/acl2027_source_lattice_pilot_20261126/lattice.jsonl"
OUT = REPO / "runs/acl2027_syntax_semantics_promptset_20261211"
RESULTS = REPO / "results/acl2027/syntax_semantics_promptset_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"
REPORT_TOPOLOGIES = {"other_agent", "other_agent_plus_object"}
LABEL_TOPOLOGIES = {"object", "other_agent_plus_object"}
CONDITIONS = ("canonical", "scramble", "telegraphic", "agreement", "nonsense", "irrelevant")
CELLS = ("PM", "FULL")
FUNCTION_WORDS = {"the", "a", "an", "while", "from", "to", "in", "of", "and", "was", "did",
                  "that", "at", "by", "with", "for", "as"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def base_sentences(world: Mapping[str, Any], cell: str) -> list[str]:
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"],
             x=world["target_object"], QB=c["queried_belief"], RE=c["reality"],
             OA=c["other_agent"], OD=c["object_distractor"])
    out = [R1.T("a_place", **v), R1.T("a_move", **v)]
    if cell == "FULL":
        out += [R1.T("a_report" if world["topology"] in REPORT_TOPOLOGIES else "a_directory", **v),
                R1.T("a_label" if world["topology"] in LABEL_TOPOLOGIES else "a_nearby", **v),
                R1.T("a_tail", **v)]
    return out


def chunk_with_locations(sentence: str, locations: Sequence[str]) -> list[str]:
    """Split into shuffled-safe units, keeping every location phrase atomic.

    Locations are carried through the split as tagged units so the final whitespace
    tokenisation cannot break them apart again.
    """
    units: list[Any] = [sentence]
    for loc in sorted(locations, key=len, reverse=True):
        nxt: list[Any] = []
        for u in units:
            if isinstance(u, tuple):
                nxt.append(u)
                continue
            if loc in u:
                parts = u.split(loc)
                for i, p in enumerate(parts):
                    if p:
                        nxt.append(p)
                    if i < len(parts) - 1:
                        nxt.append(("LOC", loc))
            else:
                nxt.append(u)
        units = nxt
    out: list[str] = []
    for u in units:
        if isinstance(u, tuple):
            out.append(u[1])
        else:
            out.extend(re.findall(r"\S+", u))
    return [p for p in out if p]


def scramble(sentence: str, locations: Sequence[str], seed: int) -> str:
    units = chunk_with_locations(sentence, locations)
    rng = random.Random(seed)
    rng.shuffle(units)
    text = " ".join(units)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text[0].upper() + text[1:] if text else text


def telegraphic(sentence: str) -> str:
    words = [w for w in sentence.split() if w.strip(".,;:").lower() not in FUNCTION_WORDS]
    text = " ".join(words)
    return text[0].upper() + text[1:] if text else text


def agreement(sentence: str) -> str:
    for a, b in ((" placed ", " place "), (" observed ", " observe "), (" moved ", " move "),
                 (" associates ", " associate "), (" lists ", " list ")):
        sentence = sentence.replace(a, b)
    return sentence


def nonsense(world: Mapping[str, Any]) -> list[str]:
    x, q = world["target_object"], world["queried_agent"]
    return [f"The {x} waited near the door while {q} read a letter.",
            f"Nothing about the {x} was written down that afternoon.",
            "Later the room was tidied and the letter was put away in a drawer."]


def irrelevant() -> list[str]:
    return ["The weather stayed mild through the afternoon and the light was steady.",
            "A delivery arrived at the front desk shortly before noon.",
            "The corridor lights were switched on and the lift was serviced on time that day."]


def render(world: Mapping[str, Any], cond: str, cell: str) -> str:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    locs = list(c.values())
    if cond in ("nonsense", "irrelevant"):
        body = nonsense(world) if cond == "nonsense" else irrelevant()
    else:
        body = base_sentences(world, cell)
        if cond == "scramble":
            # stable seed: Python's hash() is salted per process and would make prompts non-reproducible
            seeds = [int(hashlib.sha256(f"{world['world_id']}|{cell}|{i}".encode()).hexdigest()[:8], 16)
                     for i in range(len(body))]
            body = [body[0]] + [scramble(s, locs, seed=seeds[i + 1]) for i, s in enumerate(body[1:])]
        elif cond == "telegraphic":
            body = [telegraphic(s) for s in body]
        elif cond == "agreement":
            body = [agreement(s) for s in body]
    q = "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])
    return "\n\n".join([R1.T("task_line"), "CURRENT RECORD\n" + "\n".join(body), q, "Answer:"])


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
            if render(w, "canonical", "PM") != ref["prompt"]:
                raise SystemExit(f"{w['world_id']}: canonical x PM does not reproduce the lattice P+M cell")
            anchored += 1
        for cond in CONDITIONS:
            for cell in CELLS:
                prompt = render(w, cond, cell)
                low = prompt.lower()
                if cond in ("scramble", "telegraphic", "agreement"):
                    # compare against what the canonical record for this cell contains: the PM
                    # cell names only two candidates, the FULL cell names all four
                    base_low = render(w, "canonical", cell).lower()
                    bad = [c for c in cands if low.count(c) != base_low.count(c)]
                    if bad:
                        raise SystemExit(f"{w['world_id']}/{cond}/{cell}: candidate count wrong for {bad}")
                if cond in ("nonsense", "irrelevant"):
                    hit = [c for c in cands if c in low]
                    if hit:
                        raise SystemExit(f"{w['world_id']}/{cond}/{cell}: names a candidate {hit}")
                rows.append({"row_id": f"{w['world_id']}__{cond}__{cell}", "world_id": w["world_id"],
                             "split": "discovery", "condition": cond, "cell": cell,
                             "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    if anchored == 0:
        raise SystemExit("no lattice reference rows; cannot anchor canonical x PM")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "promptset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "conditions": list(CONDITIONS), "cells": list(CELLS),
                "canonical_anchored": anchored, "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_syntax_semantics_prereg_20261211.md",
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


def analyze(models: Sequence[str]) -> dict[str, Any]:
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
            key = f"{b['condition']}x{b['cell']}"
            winner = max(ROLES, key=lambda c: r["scores"][c])
            v = per.setdefault(key, {"n": 0, "qb": 0, "winners": {}, "tokens": []})
            v["n"] += 1
            v["qb"] += winner == "queried_belief"
            v["winners"][winner] = v["winners"].get(winner, 0) + 1
            v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["qb_rate"] = round(v["qb"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["winners"], v["tokens"], v["qb"]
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
