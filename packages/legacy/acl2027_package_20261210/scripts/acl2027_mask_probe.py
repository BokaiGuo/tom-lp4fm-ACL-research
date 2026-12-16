#!/usr/bin/env python3
"""Explicit-mask probe: is the licence mask computable, or simply not applied?

Motivation
----------
The per-cell decomposition and the move probe show that the candidate set is
respected (a non-candidate location never wins) while the licence relation is
not applied (a second licensed candidate displaces the answer even when the
queried agent is stated not to have observed the move). In tensor-logic terms
the model performs the projection onto the licensed candidate set but not the
step function that enforces the rule.

The access sentence ``T`` states the licensing fact but is not an instruction.
This probe adds an *instruction* that makes the step explicit, plus a
length-matched neutral instruction as the control for prompt length.

Conditions (task line only; record and candidates held fixed)
-------------------------------------------------------------
  std       the lattice task line, verbatim
  mask      std + "state only what the queried agent herself believes;
            a location she could not have observed must play no part"
  mask_len  std + a length-matched instruction carrying no licensing content

Cells: ``PM`` (placement + move) and ``FULL`` (placement + move + other-agent
+ object + access). 120 discovery worlds, 6 prompts per world.

Pre-registration: ``docs/research/acl2027_mask_probe_prereg_20261209.md``.
Condition ``std`` x ``PM`` must reproduce the lattice ``M1O0D0T0_target_first``
prompt byte for byte; this is asserted at build time.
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

import scripts.acl2027_r1_wording as R1  # noqa: E402

WORLDS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
LATTICE = REPO / "runs/acl2027_source_lattice_pilot_20261126/lattice.jsonl"
OUT = REPO / "runs/acl2027_mask_probe_20261209"
RESULTS = REPO / "results/acl2027/mask_probe_20261209"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"
PREREG = "docs/research/acl2027_mask_probe_prereg_20261209.md"
REPORT_TOPOLOGIES = {"other_agent", "other_agent_plus_object"}
LABEL_TOPOLOGIES = {"object", "other_agent_plus_object"}

STD_TASK = "Answer the final question with one location phrase only."
TASK_LINES = {
    "std": STD_TASK,
    "mask": STD_TASK + " State only what the queried agent herself believes: a location she "
                        "could not have observed must play no part in the answer.",
    "mask_len": STD_TASK + " Keep the reply short and copy the wording of the record: no "
                           "explanation, no extra punctuation, and no further detail of any kind.",
}
CELLS = {"PM": dict(M=1, O=0, D=0, T=0), "FULL": dict(M=1, O=1, D=1, T=1)}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sentences(world: Mapping[str, Any]) -> dict[str, str]:
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"],
             x=world["target_object"], QB=c["queried_belief"], RE=c["reality"],
             OA=c["other_agent"], OD=c["object_distractor"])
    report = world["topology"] in REPORT_TOPOLOGIES
    label = world["topology"] in LABEL_TOPOLOGIES
    return {"P": R1.T("a_place", **v), "M": R1.T("a_move", **v),
            "O": R1.T("a_report" if report else "a_directory", **v),
            "D": R1.T("a_label" if label else "a_nearby", **v), "T": R1.T("a_tail", **v)}


def render(world: Mapping[str, Any], cell: str, task: str) -> str:
    s, present = sentences(world), CELLS[cell]
    body = [s["P"], s["M"]] + [s[k] for k in ("O", "D") if present[k]]
    if present["T"]:
        body.append(s["T"])
    q = "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])
    return "\n\n".join([TASK_LINES[task], "CURRENT RECORD\n" + "\n".join(body), q, "Answer:"])


def build() -> dict[str, Any]:
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    lattice = {r["row_id"]: r for r in read_jsonl(LATTICE) if not r.get("prior")}
    rows, checked = [], 0
    for w in worlds:
        R1.use_world(w)
        ref = lattice.get(f"{w['world_id']}__M1O0D0T0_target_first")
        std_pm = render(w, "PM", "std")
        if ref is not None:
            if std_pm != ref["prompt"]:
                raise SystemExit(f"{w['world_id']}: std x PM does not reproduce the lattice P+M cell")
            checked += 1
        for task in TASK_LINES:
            for cell in CELLS:
                prompt = render(w, cell, task)
                rows.append({
                    "row_id": f"{w['world_id']}__{task}__{cell}", "world_id": w["world_id"],
                    "split": "discovery", "topology": w["topology"], "task": task, "cell": cell,
                    "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "candidate_answers": dict(w["candidate_answers"]),
                })
    if checked == 0:
        raise SystemExit("no lattice reference rows found; cannot verify condition std x PM")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "prompts_per_world": len(rows) // len(worlds),
                "std_matches_lattice": checked, "tasks": list(TASK_LINES), "cells": list(CELLS),
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": PREREG,
                "probe_sha256": hashlib.sha256((OUT / "probe.jsonl").read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def score(model_id: str) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.acl2027_resumable_scoring import ChunkedOutput, preflight_longest, run_chunked
    from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch

    rows = read_jsonl(OUT / "probe.jsonl")
    out = RESULTS / model_id
    from scripts.acl2027_exploratory_panel import panel_entry as _panel
    entry = _panel(model_id)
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
              "claim_eligible": False, "other_gpu_users_at_load": others, "gpu_memory_fraction": fraction,
              "scoring_contract": "joint_prompt_space_candidate_suffix_v2; raw prompt; microbatch 1"}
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
            key = f"{b['task']}x{b['cell']}"
            winner = max(ROLES, key=lambda c: r["scores"][c])
            per.setdefault(key, {"n": 0, "qb": 0, "winners": {}, "tokens": []})
            per[key]["n"] += 1
            per[key]["qb"] += winner == "queried_belief"
            per[key]["winners"][winner] = per[key]["winners"].get(winner, 0) + 1
            per[key]["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["qb_rate"] = round(v["qb"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["winners"]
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
