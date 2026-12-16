#!/usr/bin/env python3
"""P7: competitor language — is the observed-direction collapse source competition, or dilution?

P6 found that adding one competing sentence removes 0.509 of accuracy when the licensed source is
the moved-to location. But P6's competitor sentence was topology-dependent: half the worlds got an
evidence-like "report" sentence and half got a non-evidence "directory association" sentence,
pooled into one condition. Re-splitting by that hidden factor shows the effect is not uniform:

  observed,   report language    0.850 -> 0.217   (-0.633)
  observed,   directory language 0.733 -> 0.350   (-0.383)
  not_observed, report           0.500 -> 0.700   (+0.200)
  not_observed, directory        0.600 -> 0.517   (-0.083)

So a non-evidence competitor removes 0.383 as well. That means a large part of P6's effect may be
generic dilution by an extra named candidate rather than competition between licensed sources.

This set crosses access with competitor *language*, holding the named role fixed. Every competitor
names the same candidate (`other_agent`); only the language that frames it changes:

  none       no competitor sentence
  report     "M gave O a location report placing the X in the A; Q did not receive that report."
  directory  "O's directory associates the X with the A; this is a catalogue association, not a move record."
  label      "A detached label on the X names the A; the label is not evidence of any move."

Because the role is constant, any difference between the three languages is a licensing effect, and
any difference from `none` is dilution.

Conditions: 2 access x 4 competitor = 8, 120 worlds, 960 rows per model.

Usage:
  python3 scripts/acl2027_p7_competitor.py build
  python3 scripts/acl2027_p7_competitor.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p7_competitor.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p7_competitor_20261214"
RESULTS = REPO / "results/acl2027/p7_competitor_20261214"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ACCESS = ("not_observed", "observed")
COMPETITORS = ("none", "report", "directory", "label")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def correct_role(access: str) -> str:
    return "queried_belief" if access == "not_observed" else "reality"


def competitor_sentence(world: Mapping[str, Any], kind: str) -> str | None:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x, A = (world["queried_agent"], world["other_agent"], world["moving_agent"],
                     world["target_object"], c["other_agent"])
    if kind == "none":
        return None
    if kind == "report":
        return f"{m} gave {o} a location report placing the {x} in the {A}; {q} did not get it."
    if kind == "directory":
        return f"{o}'s directory associates the {x} with the {A}; this is a catalogue association, not a move record."
    if kind == "label":
        return f"A detached inventory label on the {x} names the {A}; the label is not evidence of any move at all."
    raise SystemExit(f"unknown competitor {kind}")


def sentences(world: Mapping[str, Any], access: str, competitor: str) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    out = [f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement.",
           f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.",
           f"{q} watched the move happen." if access == "observed" else f"{q} did not observe the move."]
    extra = competitor_sentence(world, competitor)
    if extra:
        out.append(extra)
    return out


def render(world: Mapping[str, Any], access: str, competitor: str) -> str:
    q, x = world["queried_agent"], world["target_object"]
    body = "\n".join(sentences(world, access, competitor))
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
            for comp in COMPETITORS:
                prompt = render(w, access, comp)
                low = prompt.lower()
                for role in ("queried_belief", "reality"):
                    if low.count(c[role]) < 1:
                        raise SystemExit(f"{w['world_id']}/{access}/{comp}: missing {role}")
                if comp == "none" and c["other_agent"] in low:
                    raise SystemExit(f"{w['world_id']}/{access}/none: other_agent leaked in")
                if comp != "none" and c["other_agent"] not in low:
                    raise SystemExit(f"{w['world_id']}/{access}/{comp}: other_agent absent")
                lens.setdefault(f"{access}|{comp}", []).append(
                    len(tok.encode(prompt, add_special_tokens=False)))
                rows.append({"row_id": f"{w['world_id']}__{access}__{comp}", "world_id": w["world_id"],
                             "split": "discovery", "access": access, "competitor": comp,
                             "correct_role": correct_role(access),
                             "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": len(ACCESS) * len(COMPETITORS),
                "access": list(ACCESS), "competitors": list(COMPETITORS),
                "correct_role_by_access": {a: correct_role(a) for a in ACCESS},
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "note": "every competitor names the same role (other_agent); only the licensing language changes",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p7_competitor_prereg_20261214.md",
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
            key = f"{b['access']}|{b['competitor']}"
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
        for access in ACCESS:
            base = per.get(f"{access}|none", {}).get("accuracy")
            for comp in COMPETITORS:
                k = f"{access}|{comp}"
                if k in per and base is not None:
                    per[k]["delta_vs_none"] = round(per[k]["accuracy"] - base, 3)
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
