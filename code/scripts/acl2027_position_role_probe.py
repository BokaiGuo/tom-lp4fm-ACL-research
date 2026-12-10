#!/usr/bin/env python3
"""Position versus role probe: does the answer follow the move sentence, or the last mention?

Protocol: ``docs/research/acl2027_position_role_prereg_20261211.md``.

The record carries two candidate-naming sentences: the move sentence `M` and the world's
report/directory sentence `O`, each naming a different candidate, in both orders and with
the two candidates assigned to the two sentence types both ways. That separates "the move
sentence sets the answer" from "the last candidate mentioned sets the answer", which every
earlier condition confounded because the move sentence was always last.

Conditions (placement always first; each with and without the access sentence T):
  move_first_A    M names other_agent,  O names object_distractor
  report_first_A  O names object_distractor, M names other_agent
  move_first_B    M names object_distractor, O names other_agent
  report_first_B  O names other_agent,  M names object_distractor

Build-time checks: each sentence names exactly its intended candidate string and not the
other's; T names neither; every prompt contains each string exactly once.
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
OUT = REPO / "runs/acl2027_position_role_probe_20261211"
RESULTS = REPO / "results/acl2027/position_role_probe_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"
REPORT_TOPOLOGIES = {"other_agent", "other_agent_plus_object"}

# condition -> (sentence order, role named by M, role named by O)
CONDITIONS = {
    "move_first_A": ("move_first", "other_agent", "object_distractor"),
    "report_first_A": ("report_first", "other_agent", "object_distractor"),
    "move_first_B": ("move_first", "object_distractor", "other_agent"),
    "report_first_B": ("report_first", "object_distractor", "other_agent"),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def move_sentence(world: Mapping[str, Any], dest: str) -> str:
    c = world["candidate_answers"]
    q, m, x = world["queried_agent"], world["moving_agent"], world["target_object"]
    return f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c[dest]}."


def report_sentence(world: Mapping[str, Any], dest: str) -> str:
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"], x=world["target_object"],
             QB=c["queried_belief"], RE=c["reality"], OA=c[dest], OD=c[dest])
    key = "a_report" if world["topology"] in REPORT_TOPOLOGIES else "a_directory"
    return R1.T(key, **v)


def render(world: Mapping[str, Any], cond: str, with_tail: bool) -> str:
    order, move_role, report_role = CONDITIONS[cond]
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"], x=world["target_object"],
             QB=c["queried_belief"], RE=c["reality"], OA=c["other_agent"], OD=c["object_distractor"])
    m_line, o_line = move_sentence(world, move_role), report_sentence(world, report_role)
    body = [R1.T("a_place", **v)]
    body += [m_line, o_line] if order == "move_first" else [o_line, m_line]
    if with_tail:
        body.append(R1.T("a_tail", **v))
    q = "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])
    return "\n\n".join([R1.T("task_line"), "CURRENT RECORD\n" + "\n".join(body), q, "Answer:"])


def build() -> dict[str, Any]:
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows = []
    for w in worlds:
        R1.use_world(w)
        c = {k: v.lower() for k, v in w["candidate_answers"].items()}
        for cond, (order, move_role, report_role) in CONDITIONS.items():
            a, b = c[move_role], c[report_role]
            if a == b:
                raise SystemExit(f"{w['world_id']}/{cond}: the two named strings coincide")
            for tail in (False, True):
                prompt = render(w, cond, tail)
                low = prompt.lower()
                if low.count(a) != 1 or low.count(b) != 1:
                    raise SystemExit(f"{w['world_id']}/{cond}: string counts a={low.count(a)} b={low.count(b)}")
                tail_txt = R1.T("a_tail", q="", o="", m="", x="", QB=c["queried_belief"], RE=c["reality"],
                                OA=c["other_agent"], OD=c["object_distractor"]).lower()
                if tail and (a in tail_txt or b in tail_txt):
                    raise SystemExit(f"{w['world_id']}/{cond}: access sentence names a candidate")
                rows.append({"row_id": f"{w['world_id']}__{cond}{'_T' if tail else ''}",
                             "world_id": w["world_id"], "split": "discovery", "topology": w["topology"],
                             "condition": cond, "tail": tail, "prompt": prompt,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "move_named": move_role, "report_named": report_role,
                             "last_named": report_role if order == "move_first" else move_role,
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "prompts_per_world": len(rows) // len(worlds),
                "conditions": list(CONDITIONS), "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_position_role_prereg_20261211.md",
                "checks": "each condition names its two intended candidates once each; access sentence names neither",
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
            per.setdefault(key, {"n": 0, "winners": {}, "move": 0, "last": 0})
            per[key]["n"] += 1
            per[key]["winners"][winner] = per[key]["winners"].get(winner, 0) + 1
            per[key]["move"] += winner == b["move_named"]
            per[key]["last"] += winner == b["last_named"]
        for v in per.values():
            v["p_move_named"] = round(v["move"] / v["n"], 3)
            v["p_last_named"] = round(v["last"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            del v["winners"], v["move"], v["last"]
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
