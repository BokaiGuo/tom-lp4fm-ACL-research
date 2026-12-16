#!/usr/bin/env python3
"""P11: is the register pull generic, or is it documentation semantics?

P10 found that 44 tokens of clerical filler raise the rate of answering the placement location by
+0.275 (`not_observed`) and +0.284 (`observed`) — the same amount in both directions, while accuracy
moves oppositely because the placement location is correct in one direction only.

There is an obvious alternative explanation. The P10 trailers are about a shift report, a
countersignature, an office file and an archive. Every one of them is a *record* — the same conceptual
domain as a belief. The pull may therefore be semantic priming from documentation words rather than
anything to do with added prose.

This set holds length fixed and varies only the domain of the filler. Every type is four clauses,
names no location, and lands at the same token count:

  doc        a shift report, a countersignature, an office file, an archive   (P10's trailers)
  weather    an overcast afternoon, rain, clearing, the rest of the week
  object     the physical condition of the object itself
  abstract   unrelated notes of no bearing on the matter
  none       no filler

Conditions: 5 filler types x 2 access = 10, 120 worlds, 1200 rows per model.

Usage:
  python3 scripts/acl2027_p11_filler_domain.py build
  python3 scripts/acl2027_p11_filler_domain.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p11_filler_domain.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p11_filler_domain_20261215"
RESULTS = REPO / "results/acl2027/p11_filler_domain_20261215"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ACCESS = ("not_observed", "observed")
FILLERS = ("none", "doc", "weather", "object", "abstract")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"

CLAUSES = {
    "doc": ["A routine shift report was filed that morning.",
            "The supervisor countersigned the report before the building closed.",
            "A second copy went into the office file for the quarter.",
            "The file is retained for the usual period and then archived."],
    "weather": ["The afternoon was overcast and the wind picked up.",
                "Rain came in shortly after and continued for several hours.",
                "By evening it had cleared and the temperature dropped.",
                "The same conditions held for the rest of the week."],
    "object": ["The {x} was dusty and had not been handled in a while.",
               "Its surface showed some wear along one edge.",
               "The fastening was loose and needed to be tightened.",
               "It was otherwise in reasonable condition for its age."],
    "abstract": ["Several unrelated notes were entered in the same period.",
                 "None of them concerned the same matter as the entry above.",
                 "Most were routine and were closed without further comment.",
                 "The remainder are still open and were left as they were."],
    "none": [],
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def correct_role(access: str) -> str:
    return "queried_belief" if access == "not_observed" else "reality"


def sentences(world: Mapping[str, Any], access: str, filler: str) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    out = [f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement.",
           f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.",
           f"{q} watched the move happen." if access == "observed" else f"{q} did not observe the move."]
    out.extend(cl.format(x=x) for cl in CLAUSES[filler])
    return out


def render(world: Mapping[str, Any], access: str, filler: str) -> str:
    q, x = world["queried_agent"], world["target_object"]
    body = "\n".join(sentences(world, access, filler))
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
            for filler in FILLERS:
                prompt = render(w, access, filler)
                low = prompt.lower()
                for role in ("queried_belief", "reality"):
                    if low.count(c[role]) < 1:
                        raise SystemExit(f"{w['world_id']}/{access}/{filler}: missing {role}")
                for role in ("other_agent", "object_distractor"):
                    if c[role] in low:
                        raise SystemExit(f"{w['world_id']}/{access}/{filler}: imports {role}")
                n = len(tok.encode(prompt, add_special_tokens=False))
                lens.setdefault(f"{access}|{filler}", []).append(n)
                rows.append({"row_id": f"{w['world_id']}__{access}__{filler}", "world_id": w["world_id"],
                             "split": "discovery", "access": access, "filler": filler,
                             "correct_role": correct_role(access), "prompt": prompt,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": len(ACCESS) * len(FILLERS),
                "access": list(ACCESS), "fillers": list(FILLERS),
                "clauses": CLAUSES,
                "correct_role_by_access": {a: correct_role(a) for a in ACCESS},
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "note": "filler domain varied at fixed length; no filler names a location",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p11_filler_domain_prereg_20261215.md",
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
            key = f"{b['access']}|{b['filler']}"
            v = per.setdefault(key, {"n": 0, "correct": 0, "w": {}, "tok": []})
            v["n"] += 1
            v["correct"] += win == b["correct_role"]
            v["w"][win] = v["w"].get(win, 0) + 1
            v["tok"].append(r["prompt_token_count"])
        for v in per.values():
            v["accuracy"] = round(v["correct"] / v["n"], 3)
            v["p_belief"] = round(v["w"].get("queried_belief", 0) / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["w"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tok"]) / len(v["tok"]), 1)
            del v["correct"], v["w"], v["tok"]
        deltas: dict[str, Any] = {}
        for access in ACCESS:
            base = per[f"{access}|none"]["p_belief"]
            deltas[access] = {f: round(per[f"{access}|{f}"]["p_belief"] - base, 3)
                              for f in FILLERS if f != "none"}
        out[m] = {"conditions": per, "belief_shift_vs_none": deltas}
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
