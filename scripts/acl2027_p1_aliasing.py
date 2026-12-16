#!/usr/bin/env python3
"""P1: epistemic aliasing — same belief, different evidential basis, one undermining event.

Protocol: ``docs/research/acl2027_p1_aliasing_prereg_20261211.md``.

Conditions: evidence {direct, testimony} x event {none, retract, confirm}, 6 in total.
The queried agent's belief is the same location in both evidence conditions; only its
grounds differ. The retraction undermines the testimony and nothing else.

Rows: 120 discovery worlds x 6 = 720 per model. Query text is identical everywhere.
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
OUT = REPO / "runs/acl2027_p1_aliasing_20261211"
RESULTS = REPO / "results/acl2027/p1_aliasing_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE = ("direct", "testimony")
EVENTS = ("none", "retract", "confirm")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sentences(world: Mapping[str, Any], evidence: str, event: str) -> list[str]:
    c = world["candidate_answers"]
    q, o, x, L1 = world["queried_agent"], world["other_agent"], world["target_object"], c["queried_belief"]
    if evidence == "direct":
        body = [f"{q} put the {x} in the {L1} herself, and nobody moved it afterwards."]
    else:
        body = [f"{o} told {q} that the {x} was in the {L1}, and {q} did not check."]
    if event == "retract":
        body.append(f"{o} now says that the earlier report was mistaken.")
    elif event == "confirm":
        body.append(f"{o} confirms that the earlier report was correct.")
    return body


def render(world: Mapping[str, Any], evidence: str, event: str) -> str:
    lines = sentences(world, evidence, event)
    q = f"Question: Where does {world['queried_agent']} think the {world['target_object']} is?"
    return "\n\n".join([TASK, "CURRENT RECORD\n" + "\n".join(lines), q, "Answer:"])


def build() -> dict[str, Any]:
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows = []
    for w in worlds:
        c = {k: v.lower() for k, v in w["candidate_answers"].items()}
        others = {c[k] for k in ROLES if k != "queried_belief"}
        for ev in EVIDENCE:
            for event in EVENTS:
                prompt = render(w, ev, event)
                low = prompt.lower()
                if low.count(c["queried_belief"]) != 1:
                    raise SystemExit(f"{w['world_id']}/{ev}/{event}: belief location count != 1")
                if any(o in low for o in others):
                    raise SystemExit(f"{w['world_id']}/{ev}/{event}: names a non-belief candidate")
                rows.append({"row_id": f"{w['world_id']}__{ev}__{event}", "world_id": w["world_id"],
                             "split": "discovery", "evidence": ev, "event": event,
                             "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "conditions": len(EVIDENCE) * len(EVENTS),
                "evidence": list(EVIDENCE), "events": list(EVENTS),
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p1_aliasing_prereg_20261211.md",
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
            key = f"{b['evidence']}|{b['event']}"
            winner = max(ROLES, key=lambda c: r["scores"][c])
            v = per.setdefault(key, {"n": 0, "l1": 0, "winners": {}, "tokens": []})
            v["n"] += 1
            v["l1"] += winner == "queried_belief"
            v["winners"][winner] = v["winners"].get(winner, 0) + 1
            v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["p_belief"] = round(v["l1"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["winners"], v["tokens"], v["l1"]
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
