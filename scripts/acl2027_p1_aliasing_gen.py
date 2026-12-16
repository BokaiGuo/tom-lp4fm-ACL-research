#!/usr/bin/env python3
"""P1 generation variant: does free generation distinguish evidential grounds?

The suffix-scored P1 probe returned p(belief) = 1.000 in all six conditions, which is the
pre-registered aliasing null — but the closed four-candidate set offers no way to answer
"she has no belief", so the null is partly forced by the interface.

This variant runs the same prompts through greedy generation and classifies the output:

  option        the model named one of the four candidates
  echo_context  it copied a span of the record (selection failure)
  gibberish     no shared span (decoding failure)
  abstain       it produced a refusal / uncertainty phrase and no candidate

`abstain` is the category the suffix scorer cannot represent, and it is the one that decides
whether the model tracks evidential grounds.

Usage:
  python3 scripts/acl2027_p1_aliasing_gen.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p1_aliasing_gen.py analyze --models qwen3_8b_instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PROBE = REPO / "runs/acl2027_p1_aliasing_20261211/probe.jsonl"
OUT = REPO / "results/acl2027/p1_aliasing_gen_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"
ABSTAIN_MARKERS = ("not know", "unknown", "unsure", "uncertain", "cannot say", "can't say",
                   "no longer", "no idea", "unclear", "not sure", "does not know", "doesn't know")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def classify(text: str, cands: Mapping[str, str]) -> tuple[str, str | None]:
    low = text.lower()
    hits = [(low.find(v.lower()), -len(v), role) for role, v in cands.items() if v.lower() in low]
    if hits:
        return "option", min(hits)[2]
    if any(m in low for m in ABSTAIN_MARKERS):
        return "abstain", None
    if not low.strip():
        return "empty", None
    words = [w for w in low.replace("\n", " ").split() if len(w) >= 4]
    return ("echo_context" if any(w in " ".join(cands.values()).lower() for w in words) else "gibberish"), None


def score(model_id: str) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_crosstask_heuristics import generate
    from scripts.acl2027_exploratory_panel import panel_entry
    from scripts.acl2027_gpu_exclusive import other_gpu_users

    rows = read_jsonl(PROBE)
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
            cls, role = classify(text, r["candidate_answers"])
            recs.append({"row_id": r["row_id"], "world_id": r["world_id"],
                         "evidence": r["evidence"], "event": r["event"],
                         "text": text, "output_class": cls, "gen_role": role})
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
        for key in sorted({f"{r['evidence']}|{r['event']}" for r in rows}):
            rs = [r for r in rows if f"{r['evidence']}|{r['event']}" == key]
            n = len(rs)
            cls = Counter(r["output_class"] for r in rs)
            roles = Counter(r["gen_role"] for r in rs if r["gen_role"])
            per[key] = {"n": n,
                        "p_belief": round(roles.get("queried_belief", 0) / n, 3),
                        "p_abstain": round(cls.get("abstain", 0) / n, 3),
                        "p_option": round(cls.get("option", 0) / n, 3),
                        "classes": dict(cls.most_common()),
                        "roles": dict(roles.most_common())}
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
