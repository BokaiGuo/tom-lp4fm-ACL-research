#!/usr/bin/env python3
"""P10: the length slope, with nothing else varying.

P8 found that neutral text naming no location cost 0.209 of accuracy in the `not_observed` direction.
P9 appended a single trailing clause (+17.0 tokens) and found +0.042 — the opposite sign. The two
cannot both be right, and P9's length factor is not usable as a test: its trailer was appended to
whichever sentence happened to be last, so it attached to the access sentence in one cell and to the
directory sentence in another, and its content ("the entry") referred back to whatever preceded it.

This set isolates length properly:

  record   placement | one move | access sentence | [trailer 1] | [trailer 2] | [trailer 3] | [trailer 4]
  levels   0..4, cumulative, so level k is level k-1 plus one clause
  trailers identical strings in every cell, self-contained, naming no location and referring to
           nothing in the record

The span is ~42 tokens, twice P9's manipulation and 1.5x P8's, and it is built from four separate
clauses rather than one long one, so no single clause can carry the effect.

Conditions: 5 length levels x 2 access = 10, 120 worlds, 1200 rows per model.

Usage:
  python3 scripts/acl2027_p10_length_slope.py build
  python3 scripts/acl2027_p10_length_slope.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p10_length_slope.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p10_length_slope_20261215"
RESULTS = REPO / "results/acl2027/p10_length_slope_20261215"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ACCESS = ("not_observed", "observed")
LEVELS = (0, 1, 2, 3, 4)
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"

# Self-contained, location-free, and referring to nothing in the record.
TRAILERS = (
    "A routine shift report was filed that morning.",
    "The supervisor countersigned the report before the building closed.",
    "A second copy went into the office file for the quarter.",
    "The file is retained for the usual period and then archived.",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def correct_role(access: str) -> str:
    return "queried_belief" if access == "not_observed" else "reality"


def sentences(world: Mapping[str, Any], access: str, level: int) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    out = [f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement.",
           f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.",
           f"{q} watched the move happen." if access == "observed" else f"{q} did not observe the move."]
    out.extend(TRAILERS[:level])
    return out


def render(world: Mapping[str, Any], access: str, level: int) -> str:
    q, x = world["queried_agent"], world["target_object"]
    body = "\n".join(sentences(world, access, level))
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
            for level in LEVELS:
                prompt = render(w, access, level)
                low = prompt.lower()
                for role in ("queried_belief", "reality"):
                    if low.count(c[role]) < 1:
                        raise SystemExit(f"{w['world_id']}/{access}/{level}: missing {role}")
                # a location-free trailer must not introduce any candidate
                for role in ("other_agent", "object_distractor"):
                    if c[role] in low:
                        raise SystemExit(f"{w['world_id']}/{access}/{level}: trailer imported {role}")
                n = len(tok.encode(prompt, add_special_tokens=False))
                lens.setdefault(f"{access}|{level}", []).append(n)
                rows.append({"row_id": f"{w['world_id']}__{access}__L{level}", "world_id": w["world_id"],
                             "split": "discovery", "access": access, "level": level,
                             "correct_role": correct_role(access), "prompt": prompt,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": len(ACCESS) * len(LEVELS),
                "access": list(ACCESS), "levels": list(LEVELS), "trailers": list(TRAILERS),
                "correct_role_by_access": {a: correct_role(a) for a in ACCESS},
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "note": "length isolated: identical cumulative trailers at the end of the record, nothing else varies",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p10_length_slope_prereg_20261215.md",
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
            key = f"{b['access']}|L{b['level']}"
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
        fits: dict[str, Any] = {}
        for access in ACCESS:
            pts = [(per[f"{access}|L{L}"]["mean_prompt_tokens"],
                    per[f"{access}|L{L}"]["accuracy"]) for L in LEVELS]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            sxy = sum((x - mx) * (y - my) for x, y in pts)
            syy = sum((y - my) ** 2 for y in ys)
            slope = sxy / sxx if sxx else 0.0
            r2 = (sxy ** 2) / (sxx * syy) if sxx and syy else 0.0
            fits[access] = {"slope_per_token": round(slope, 5), "r2": round(r2, 3),
                            "span_tokens": round(max(xs) - min(xs), 1),
                            "span_accuracy": round(max(ys) - min(ys), 3),
                            "end_to_end": round(ys[-1] - ys[0], 3),
                            "monotone": bool(all(ys[i] >= ys[i + 1] for i in range(len(ys) - 1))
                                             or all(ys[i] <= ys[i + 1] for i in range(len(ys) - 1)))}
        out[m] = {"conditions": per, "fits": fits}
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
