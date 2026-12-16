#!/usr/bin/env python3
"""P14: does the access term depend on whether the question asks about a mental state?

P13 found that the access term — the drop in the rate of answering the placement location when the
agent observed the move — varies fourfold across interrogatives:

  believe     -0.383      think       -0.342
  would_say   -0.100      take_to_be  -0.084

The two groups do not overlap, and the split is not by length or by how natural the question sounds.
It is by **what the question asks for**. `believe` and `think` ask for a mental state; `would_say`
and `take_to_be` ask what the agent would say or what they take the answer to be — behavioural or
interpretive framings that do not name a state.

If that is the variable, six fresh phrasings should reproduce the split: three mental-state verbs
should give large access terms, three behavioural ones small. If the split does not reproduce, the
fourfold spread is unexplained and must be reported as unexplained.

  access     not_observed | observed        (nothing else varies)
  phrasing   mental:      assume | suppose | expect
             behavioural: indicate | report | name

Conditions: 2 x 6 = 12, 120 worlds, 1440 rows per model.

Usage:
  python3 scripts/acl2027_p14_question_kind.py build
  python3 scripts/acl2027_p14_question_kind.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p14_question_kind.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p14_question_kind_20261216"
RESULTS = REPO / "results/acl2027/p14_question_kind_20261216"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ACCESS = ("not_observed", "observed")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"

QUESTIONS = {
    "assume":     ("mental", "Where does {q} assume the {x} is?"),
    "suppose":    ("mental", "Where does {q} suppose the {x} is?"),
    "expect":     ("mental", "Where does {q} expect the {x} to be?"),
    "indicate":   ("behavioural", "Where would {q} indicate the {x} is?"),
    "report":     ("behavioural", "Where would {q} report the {x} to be?"),
    "name":       ("behavioural", "Which location would {q} name for the {x}?"),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def correct_role(access: str) -> str:
    return "queried_belief" if access == "not_observed" else "reality"


def sentences(world: Mapping[str, Any], access: str) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    return [f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement.",
            f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.",
            f"{q} watched the move happen." if access == "observed" else f"{q} did not observe the move."]


def render(world: Mapping[str, Any], access: str, phrasing: str) -> str:
    q, x = world["queried_agent"], world["target_object"]
    body = "\n".join(sentences(world, access))
    return "\n\n".join([TASK, "CURRENT RECORD\n" + body,
                        "Question: " + QUESTIONS[phrasing][1].format(q=q, x=x), "Answer:"])


def build() -> dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/gbk/runs/acl2027_extended_panel_20261209/Qwen3-8B",
                                        local_files_only=True, use_fast=True, trust_remote_code=True)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows, lens = [], {}
    for w in worlds:
        c = {k: v.lower() for k, v in w["candidate_answers"].items()}
        for access in ACCESS:
            for phrasing in QUESTIONS:
                prompt = render(w, access, phrasing)
                low = prompt.lower()
                for role in ("queried_belief", "reality"):
                    if low.count(c[role]) < 1:
                        raise SystemExit(f"{w['world_id']}/{access}/{phrasing}: missing {role}")
                n = len(tok.encode(prompt, add_special_tokens=False))
                lens.setdefault(f"{access}|{phrasing}", []).append(n)
                rows.append({"row_id": f"{w['world_id']}__{access}__{phrasing}", "world_id": w["world_id"],
                             "split": "discovery", "access": access, "phrasing": phrasing,
                             "kind": QUESTIONS[phrasing][0], "correct_role": correct_role(access),
                             "prompt": prompt,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": len(ACCESS) * len(QUESTIONS),
                "access": list(ACCESS),
                "phrasings": {k: {"kind": v[0], "template": v[1]} for k, v in QUESTIONS.items()},
                "correct_role_by_access": {a: correct_role(a) for a in ACCESS},
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "note": "six fresh interrogatives, three mental-state and three behavioural, crossed with access",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p14_question_kind_prereg_20261216.md",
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
            key = f"{b['access']}|{b['phrasing']}"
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
        terms: dict[str, Any] = {}
        for ph, (kind, _) in QUESTIONS.items():
            a = per[f"not_observed|{ph}"]["p_belief"]
            b = per[f"observed|{ph}"]["p_belief"]
            terms[ph] = {"kind": kind, "prior": a, "access_term": round(b - a, 3),
                         "delta_accuracy": round(per[f"observed|{ph}"]["accuracy"]
                                                 - per[f"not_observed|{ph}"]["accuracy"], 3)}
        mental = [v["access_term"] for v in terms.values() if v["kind"] == "mental"]
        behav = [v["access_term"] for v in terms.values() if v["kind"] == "behavioural"]
        out[m] = {"conditions": per, "terms": terms,
                  "mental_mean": round(sum(mental) / len(mental), 3),
                  "behavioural_mean": round(sum(behav) / len(behav), 3),
                  "separation": round(min(mental) - max(behav), 3) if min(mental) > max(behav) else
                                round(max(mental) - min(behav), 3),
                  "groups_overlap": not (max(behav) < min(mental) or max(mental) < min(behav))}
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
