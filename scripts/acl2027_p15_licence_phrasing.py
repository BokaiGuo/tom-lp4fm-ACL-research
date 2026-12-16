#!/usr/bin/env python3
"""P15: phrasing range for the licence contrast.

P7 measured the licence contrast — a report sentence costs accuracy relative to a directory sentence
naming the same role — at +0.175 in the observed direction, with a sampling interval of [+0.092,
+0.258]. P13 then showed that the *access* term moves by up to 0.30 across interrogatives with
non-overlapping intervals. The licence contrast has never been tested against that lever.

If it survives four phrasings with a consistent sign, it is quotable with a range. If its sign flips,
it is a single-wording artefact like the accuracy reversal was in P13.

  record      placement | one move | access sentence | competitor
  access      observed only            (the direction where the contrast lives)
  competitor  none | report | directory   (all three name the same role)
  phrasing    think | would_say | believe | take_to_be

Conditions: 1 x 3 x 4 = 12, 120 worlds, 1440 rows per model. Correct answer is the moved-to location.

Usage:
  python3 scripts/acl2027_p15_licence_phrasing.py build
  python3 scripts/acl2027_p15_licence_phrasing.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p15_licence_phrasing.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p15_licence_phrasing_20261216"
RESULTS = REPO / "results/acl2027/p15_licence_phrasing_20261216"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
COMPETITORS = ("none", "report", "directory")
PHRASINGS = ("think", "would_say", "believe", "take_to_be")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"

QUESTION = {
    "think": "Where does {q} think the {x} is?",
    "would_say": "Where would {q} say the {x} is?",
    "believe": "What location does {q} believe the {x} is in?",
    "take_to_be": "Where does {q} take the {x} to be?",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sentences(world: Mapping[str, Any], competitor: str) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x, A = (world["queried_agent"], world["other_agent"], world["moving_agent"],
                     world["target_object"], c["other_agent"])
    out = [f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement.",
           f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.",
           f"{q} watched the move happen."]
    if competitor == "report":
        out.append(f"{m} gave {o} a location report placing the {x} in the {A}; {q} did not get it.")
    elif competitor == "directory":
        out.append(f"{o}'s directory associates the {x} with the {A}; this is a catalogue association, not a move record.")
    return out


def render(world: Mapping[str, Any], competitor: str, phrasing: str) -> str:
    q, x = world["queried_agent"], world["target_object"]
    body = "\n".join(sentences(world, competitor))
    return "\n\n".join([TASK, "CURRENT RECORD\n" + body,
                        "Question: " + QUESTION[phrasing].format(q=q, x=x), "Answer:"])


def build() -> dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/gbk/runs/acl2027_extended_panel_20261209/Qwen3-8B",
                                        local_files_only=True, use_fast=True, trust_remote_code=True)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows, lens = [], {}
    for w in worlds:
        c = {k: v.lower() for k, v in w["candidate_answers"].items()}
        for comp in COMPETITORS:
            for ph in PHRASINGS:
                prompt = render(w, comp, ph)
                low = prompt.lower()
                for role in ("queried_belief", "reality"):
                    if low.count(c[role]) < 1:
                        raise SystemExit(f"{w['world_id']}/{comp}/{ph}: missing {role}")
                if comp == "none" and c["other_agent"] in low:
                    raise SystemExit(f"{w['world_id']}/none: competitor leaked")
                if comp != "none" and c["other_agent"] not in low:
                    raise SystemExit(f"{w['world_id']}/{comp}: competitor absent")
                n = len(tok.encode(prompt, add_special_tokens=False))
                lens.setdefault(f"{comp}|{ph}", []).append(n)
                rows.append({"row_id": f"{w['world_id']}__{comp}__{ph}", "world_id": w["world_id"],
                             "split": "discovery", "competitor": comp, "phrasing": ph,
                             "access": "observed", "correct_role": "reality",
                             "prompt": prompt,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": len(COMPETITORS) * len(PHRASINGS),
                "competitors": list(COMPETITORS), "phrasings": list(PHRASINGS),
                "questions": QUESTION,
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "note": "licence contrast (report vs directory) measured under four interrogatives; observed direction only",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p15_licence_phrasing_prereg_20261216.md",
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
            key = f"{b['competitor']}|{b['phrasing']}"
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
        licence = {}
        for ph in PHRASINGS:
            clean = per[f"none|{ph}"]["accuracy"]
            c = round(per[f"report|{ph}"]["accuracy"] - per[f"directory|{ph}"]["accuracy"], 3)
            licence[ph] = {
                "none": clean,
                "report": per[f"report|{ph}"]["accuracy"],
                "directory": per[f"directory|{ph}"]["accuracy"],
                "headroom": round(1.0 - clean, 3),
                "compressed": (1.0 - clean) < 0.15,
                "licence_contrast": c,
                "contrast_over_headroom": round(abs(c) / (1.0 - clean), 3) if clean < 1.0 else None,
                "cost_vs_none": round(per[f"report|{ph}"]["accuracy"] - clean, 3)}
        usable = {k: v["licence_contrast"] for k, v in licence.items() if not v["compressed"]}
        out[m] = {"conditions": per, "licence": licence,
                  "usable_phrasings": sorted(usable),
                  "signs": [v["licence_contrast"] for v in licence.values()],
                  "all_negative": all(v["licence_contrast"] < 0 for v in licence.values()),
                  "all_negative_uncompressed": all(x < 0 for x in usable.values()) if usable else None,
                  "range": round(max(v["licence_contrast"] for v in licence.values())
                                 - min(v["licence_contrast"] for v in licence.values()), 3),
                  "range_uncompressed": (round(max(usable.values()) - min(usable.values()), 3)
                                         if usable else None)}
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
