#!/usr/bin/env python3
"""P0 destination variant: does free generation follow the named candidate?

The suffix-scored destination probe found that the answer becomes whichever candidate the
move sentence names (`other_agent` 0.475, `object` 0.575, `reality` 0.000 in the other
conditions, Qwen3-8B). That result was measured through a closed candidate set, so it is
exposed to the same interface objection as every other number in the programme.

This script takes the same prompts and measures both read-outs in one pass: greedy
generation parsed to a candidate, and the suffix argmax over the same four candidates.

Conditions: `std` (names reality), `dest_other` (names other_agent), `dest_obj` (names
object_distractor), no access sentence. 360 rows per model.

Usage:
  python3 scripts/acl2027_p0_destination.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p0_destination.py analyze --models qwen3_8b_instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PROBE = REPO / "runs/acl2027_candidate_destination_probe_20261210/probe.jsonl"
OUT = REPO / "results/acl2027/p0_destination_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def score(model_id: str) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_crosstask_heuristics import generate
    from scripts.acl2027_exploratory_panel import panel_entry
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch

    rows = [r for r in read_jsonl(PROBE) if not r.get("tail")]
    out_dir = OUT / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    others = other_gpu_users()
    fraction = {**P.DEFAULT_GPU_MEMORY_FRACTION, "qwen3_8b_instruct": 0.85}.get(model_id, 0.97)
    model, tok = P.load_model(Path(files["path"]), fraction, 24, out_dir / "offload")

    recs = []
    with torch.inference_mode():
        for r in rows:
            text = generate(model, tok, r["prompt"])
            sc, _, _, n = score_candidate_batch(model, tok, [{**r, "cell_id": r["row_id"]}])
            low = text.lower()
            hits = [(low.find(v.lower()), -len(v), role) for role, v in r["candidate_answers"].items()
                    if v.lower() in low]
            gen_role = min(hits)[2] if hits else None
            recs.append({"row_id": r["row_id"], "world_id": r["world_id"],
                         "condition": r["condition"], "named_role": r["named_role"],
                         "text": text, "gen_role": gen_role,
                         "scores": sc[0], "prompt_token_count": n[0],
                         "candidates": dict(r["candidate_answers"])})
    (out_dir / "generations.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs), encoding="utf-8")
    report = {"model": model_id, "rows": len(recs), "evidence_class": EVIDENCE_CLASS,
              "claim_eligible": False, "other_gpu_users_at_load": others,
              "decoding": {"strategy": "greedy", "max_new_tokens": 16, "chat_template": False}}
    (out_dir / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze(models: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}
    for m in models:
        path = OUT / m / "generations.jsonl"
        if not path.is_file():
            out[m] = {"status": "not scored"}
            continue
        rows = read_jsonl(path)
        per: dict[str, Any] = {}
        for cond in sorted({r["condition"] for r in rows}):
            rs = [r for r in rows if r["condition"] == cond]
            n = len(rs)
            gen_w = Counter(r["gen_role"] for r in rs)
            lp_w = Counter(max(ROLES, key=lambda c: r["scores"][c]) for r in rs)
            agree = sum(1 for r in rs if r["gen_role"] == max(ROLES, key=lambda c: r["scores"][c]))
            per[cond] = {
                "n": n,
                "p_gen_named": round(sum(1 for r in rs if r["gen_role"] == r["named_role"]) / n, 3),
                "p_lp_named": round(sum(1 for r in rs
                                        if max(ROLES, key=lambda c: r["scores"][c]) == r["named_role"]) / n, 3),
                "p_gen_reality": round(gen_w.get("reality", 0) / n, 3),
                "p_lp_reality": round(lp_w.get("reality", 0) / n, 3),
                "agreement": round(agree / n, 3),
                "gen_winners": dict(gen_w.most_common()),
                "lp_winners": dict(lp_w.most_common()),
            }
        out[m] = per
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model-analysis-id", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    if args.cmd == "score":
        print(json.dumps(score(args.model_analysis_id), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
