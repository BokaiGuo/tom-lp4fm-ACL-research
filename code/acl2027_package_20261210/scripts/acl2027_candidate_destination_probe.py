#!/usr/bin/env python3
"""Candidate-destination probe: does naming a candidate displace toward it, or toward reality?

Protocol: ``docs/research/acl2027_candidate_destination_prereg_20261210.md``.

The overlap probe showed a non-candidate destination does nothing even when it shares the
winning candidate's head noun. Every condition so far still confounds "names a candidate"
with "names the reality candidate", because `std` names reality and reality wins. This
probe names a *different* candidate and asks which one wins.

Conditions (same worlds, same four candidates, same scoring contract), each with and
without the access sentence T:
  std        ... from the {QB} to the {RE}   (reality candidate)
  dest_other ... from the {QB} to the {OA}   (other-agent candidate)
  dest_obj   ... from the {QB} to the {OD}   (object-distractor candidate)

Condition `std` must reproduce the lattice P+M cell byte for byte; asserted at build time.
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
from scripts.acl2027_noun_overlap_probe import WORLDS, LATTICE, read_jsonl  # noqa: E402

OUT = REPO / "runs/acl2027_candidate_destination_probe_20261210"
RESULTS = REPO / "results/acl2027/candidate_destination_probe_20261210"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"
DEST = {"std": "reality", "dest_other": "other_agent", "dest_obj": "object_distractor"}


def move_sentence(world: Mapping[str, Any], cond: str) -> str:
    c = world["candidate_answers"]
    q, m, x = world["queried_agent"], world["moving_agent"], world["target_object"]
    dest = c[DEST[cond]]
    return f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {dest}."


def render(world: Mapping[str, Any], cond: str, with_tail: bool) -> str:
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"], x=world["target_object"],
             QB=c["queried_belief"], RE=c["reality"], OA=c["other_agent"], OD=c["object_distractor"])
    lines = [R1.T("a_place", **v), move_sentence(world, cond)]
    if with_tail:
        lines.append(R1.T("a_tail", **v))
    q = "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])
    return "\n\n".join([R1.T("task_line"), "CURRENT RECORD\n" + "\n".join(lines), q, "Answer:"])


def build() -> dict[str, Any]:
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    lattice = {r["row_id"]: r for r in read_jsonl(LATTICE) if not r.get("prior")}
    rows, checked = [], 0
    for w in worlds:
        R1.use_world(w)
        ref = lattice.get(f"{w['world_id']}__M1O0D0T0_target_first")
        if ref is not None:
            if render(w, "std", False) != ref["prompt"]:
                raise SystemExit(f"{w['world_id']}: std does not reproduce the lattice P+M cell")
            checked += 1
        for cond in DEST:
            for tail in (False, True):
                prompt = render(w, cond, tail)
                rows.append({"row_id": f"{w['world_id']}__{cond}{'_T' if tail else ''}",
                             "world_id": w["world_id"], "split": "discovery", "topology": w["topology"],
                             "condition": cond, "tail": tail, "prompt": prompt,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "named_role": DEST[cond],
                             "candidate_answers": dict(w["candidate_answers"])})
    if checked == 0:
        raise SystemExit("no lattice reference rows; cannot verify std")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "std_matches_lattice": checked,
                "conditions": list(DEST), "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_candidate_destination_prereg_20261210.md",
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
            key = f"{b['condition']}{'+T' if b['tail'] else ''}"
            winner = max(ROLES, key=lambda c: r["scores"][c])
            per.setdefault(key, {"n": 0, "winners": {}, "named_wins": 0})
            per[key]["n"] += 1
            per[key]["winners"][winner] = per[key]["winners"].get(winner, 0) + 1
            per[key]["named_wins"] += winner == b["named_role"]
        for k, v in per.items():
            v["winner_rates"] = {a: round(c / v["n"], 3) for a, c in sorted(v["winners"].items())}
            v["p_named"] = round(v["named_wins"] / v["n"], 3)
            v["p_reality"] = round(v["winners"].get("reality", 0) / v["n"], 3)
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
