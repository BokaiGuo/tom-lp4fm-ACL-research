#!/usr/bin/env python3
"""P3: relational complexity — composition depth and question order, candidate count held fixed.

The B1 composition failure confounded two things: the number of sources and the number of
relations that must be chained. This set holds the candidate set at four throughout and
varies only:

  depth      how many unobserved moves separate the belief from the current state (1/2/3)
  question   first-order belief ("where does Q think it is") vs nested belief
             ("where does O think Q thinks it is")

Both questions have the same correct answer (the placement location), so any difference is
computational, not a difference in which candidate is correct.

Conditions: 3 depths x 2 questions = 6, 120 worlds, 720 rows per model.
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
OUT = REPO / "runs/acl2027_p3_complexity_20261212"
RESULTS = REPO / "results/acl2027/p3_complexity_20261212"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
DEPTHS = (1, 2, 3)
QUESTIONS = ("belief", "nested")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"
CHAIN = ("queried_belief", "reality", "other_agent", "object_distractor")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sentences(world: Mapping[str, Any], depth: int) -> list[str]:
    c = world["candidate_answers"]
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    chain = [c[CHAIN[i]] for i in range(depth + 1)]
    out = [f"{q} placed the {x} in the {chain[0]} while {o} observed the placement."]
    out.append(f"After {q} left, {m} moved the {x} from the {chain[0]} to the {chain[1]}.")
    for i in range(2, depth + 1):
        out.append(f"Later, {m} moved the {x} again, from the {chain[i - 1]} to the {chain[i]}.")
    out.append(f"{q} did not observe any of the moves.")
    return out


def question(world: Mapping[str, Any], qtype: str) -> str:
    q, o, x = world["queried_agent"], world["other_agent"], world["target_object"]
    if qtype == "belief":
        return f"Question: Where does {q} think the {x} is?"
    return f"Question: Where does {o} think {q} thinks the {x} is?"


def render(world: Mapping[str, Any], depth: int, qtype: str) -> str:
    return "\n\n".join([TASK, "CURRENT RECORD\n" + "\n".join(sentences(world, depth)),
                        question(world, qtype), "Answer:"])


def build() -> dict[str, Any]:
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows = []
    for w in worlds:
        c = {k: v.lower() for k, v in w["candidate_answers"].items()}
        for depth in DEPTHS:
            for qtype in QUESTIONS:
                prompt = render(w, depth, qtype)
                low = prompt.lower()
                # every location used in the chain must appear once per its role in the chain
                for i in range(depth + 1):
                    role = CHAIN[i]
                    if low.count(c[role]) < 1:
                        raise SystemExit(f"{w['world_id']}/{depth}/{qtype}: missing {role}")
                rows.append({"row_id": f"{w['world_id']}__d{depth}__{qtype}", "world_id": w["world_id"],
                             "split": "discovery", "depth": depth, "question": qtype,
                             "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds), "conditions": len(DEPTHS) * len(QUESTIONS),
                "depths": list(DEPTHS), "questions": list(QUESTIONS),
                "note": "candidate set fixed at four; only chain depth and question order vary",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p3_complexity_prereg_20261212.md",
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
            key = f"d{b['depth']}|{b['question']}"
            winner = max(ROLES, key=lambda c: r["scores"][c])
            v = per.setdefault(key, {"n": 0, "belief": 0, "winners": {}, "tokens": []})
            v["n"] += 1
            v["belief"] += winner == "queried_belief"
            v["winners"][winner] = v["winners"].get(winner, 0) + 1
            v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["p_belief"] = round(v["belief"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["belief"], v["winners"], v["tokens"]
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
