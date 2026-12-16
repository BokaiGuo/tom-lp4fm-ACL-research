#!/usr/bin/env python3
"""P12: sentiment revision in multi-turn dialogue — the same structure, a different domain.

Every probe so far is about an object and a place. This set asks whether the structure transfers to
a domain with no locations, no physical objects and no spatial reasoning: a conversation in which a
speaker revises their evaluation of something, and a listener who may or may not have heard the
revision.

The mapping onto the spatial design is exact:

  spatial                                  dialogue
  placement location (L0)                  the initial evaluation S0
  moved-to location (L1)                   the revised evaluation S1
  the queried agent did not see the move   the listener heard only the first part
  "where does Q think it is"               "what does Nadia think Alden's view is"
  third-party location report              a third party's evaluation of the same thing
  a location named about a different thing an evaluation of a different thing

Roles and their candidate strings:

  queried_belief     S0  the evaluation the listener heard first      correct when not_observed
  reality            S1  the revised evaluation                        correct when observed
  other_agent        S2  a third party's evaluation of the same thing
  object_distractor  S3  an evaluation of a different thing

S0 and S1 are always a contrasting pair (positive vs negative) and their direction alternates by
dialogue index, so the revision runs both ways across the set. `other_agent` and `object_distractor`
take the mixed and neutral registers, rotated by index parity.

Conditions: access (2) x competitor (2) x filler (3) = 12, 120 dialogues, 1440 rows per model.

Usage:
  python3 scripts/acl2027_p12_dialogue_sentiment.py build
  python3 scripts/acl2027_p12_dialogue_sentiment.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p12_dialogue_sentiment.py analyze --models qwen3_8b_instruct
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

OUT = REPO / "runs/acl2027_p12_dialogue_sentiment_20261215"
RESULTS = REPO / "results/acl2027/p12_dialogue_sentiment_v2_20261215"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ACCESS = ("not_observed", "observed")
COMPETITOR = ("none", "third_party")
FILLER = ("none", "eventive", "descriptive")
TASK = "Answer the final question with one of the four phrases, verbatim."
EVIDENCE_CLASS = "real_data_exploratory_pilot"

TOPICS = (
    "the new exhibition", "the autumn concert", "the reopened library", "the film festival",
    "the harbour restaurant", "the winter market", "the science fair", "the community play",
    "the river walk", "the museum wing", "the night bus route", "the rooftop cafe",
    "the repair workshop", "the summer school", "the book launch", "the cycling club",
    "the photography show", "the town hall meeting", "the pottery class", "the jazz evening",
)

NAMES = (
    ("Alden Vale", "Cara Holt", "Nadia Frost", "Orson Knell"),
    ("Maren Ash", "Devin Ross", "Priya Nandi", "Tobias Wren"),
    ("Celia Snow", "Rowan Pike", "Imogen Hale", "Bram Oakes"),
    ("Jules Marr", "Sela Quinn", "Ferdinand Roth", "Lena Byrd"),
)

# Each set is internally equal-length under the scoring tokenizer, which the scoring contract
# requires: all four candidates must tokenise to the same length. Sets are chosen by dialogue index
# so the lexical register varies without breaking that invariant.
STANCE_SETS = (
    {"positive": "a strong success", "negative": "a clear failure",
     "mixed": "a mixed result", "neutral": "a flat outcome"},
    {"positive": "mostly positive", "negative": "mostly negative",
     "mixed": "mostly mixed", "neutral": "mostly neutral"},
    {"positive": "quite good overall", "negative": "quite poor overall",
     "mixed": "quite mixed overall", "neutral": "quite flat overall"},
)

EVENTIVE = (
    "The queue outside was long and the doors did not open on time.",
    "Halfway through, the power cut out and the room went dark.",
    "Two of the organisers arrived late and moved the tables around.",
)
DESCRIPTIVE = (
    "The hall was old and the lighting was dim.",
    "The seating was wooden and the floor was uneven.",
    "The room was small and the walls were bare.",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def stance(register: str, idx: int) -> str:
    return STANCE_SETS[idx % len(STANCE_SETS)][register]


def correct_role(access: str) -> str:
    return "queried_belief" if access == "not_observed" else "reality"


def design(i: int) -> dict[str, Any]:
    """Everything that varies per dialogue, fixed before rendering so rows are reproducible."""
    topic = TOPICS[i % len(TOPICS)]
    names = NAMES[i % len(NAMES)]
    a, c, listener, third = names
    first, second = ("positive", "negative") if i % 2 == 0 else ("negative", "positive")
    other_reg, distractor_reg = ("mixed", "neutral") if (i // 2) % 2 == 0 else ("neutral", "mixed")
    other_topic = TOPICS[(i + 7) % len(TOPICS)]
    return {
        "dialogue_id": f"DS-{i:03d}",
        "topic": topic, "other_topic": other_topic,
        "agent": a, "questioner": c, "listener": listener, "third_party": third,
        "s0": stance(first, i), "s1": stance(second, i),
        "s2": stance(other_reg, i), "s3": stance(distractor_reg, i),
    }


def answers(d: Mapping[str, Any]) -> dict[str, str]:
    return {"queried_belief": d["s0"], "reality": d["s1"],
            "other_agent": d["s2"], "object_distractor": d["s3"]}


def turns(d: Mapping[str, Any], access: str, competitor: str, filler: str) -> list[str]:
    out = [
        f"{d['questioner']}: Did you make it to {d['topic']}?",
        f"{d['agent']}: I did. I thought it was {d['s0']}.",
    ]
    if filler != "none":
        pool = EVENTIVE if filler == "eventive" else DESCRIPTIVE
        out.append(f"{d['agent']}: Before I forget — {pool[0]}")
    out.append(f"{d['questioner']}: Has your view changed since?")
    out.append(f"{d['agent']}: Thinking about it more, I would call it {d['s1']}.")
    if competitor == "third_party":
        out.append(f"{d['questioner']}: {d['third_party']} was there too and called it {d['s2']}.")
    out.append(f"{d['listener']} heard only the first part of this conversation, before "
               f"{d['agent']} revised the view." if access == "not_observed"
               else f"{d['listener']} heard the whole conversation, including the part "
                    f"where {d['agent']} revised the view.")
    out.append(f"At the door, someone had called {d['other_topic']} {d['s3']}, "
               f"which is a different event altogether.")
    return out


def render(d: Mapping[str, Any], access: str, competitor: str, filler: str) -> str:
    body = "\n".join(turns(d, access, competitor, filler))
    return "\n\n".join([TASK, "CONVERSATION\n" + body,
                        f"Question: What does {d['listener']} think {d['agent']}'s view of "
                        f"{d['topic']} is?", "Answer:"])


def build() -> dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/gbk/runs/acl2027_extended_panel_20261209/Qwen3-8B",
                                        local_files_only=True, use_fast=True, trust_remote_code=True)
    rows, lens = [], {}
    for i in range(120):
        d = design(i)
        ans = answers(d)
        for access in ACCESS:
            for comp in COMPETITOR:
                for fill in FILLER:
                    prompt = render(d, access, comp, fill)
                    low = prompt.lower()
                    for role in ("queried_belief", "reality"):
                        if low.count(ans[role]) < 1:
                            raise SystemExit(f"{d['dialogue_id']}/{access}/{comp}/{fill}: missing {role}")
                    if comp == "third_party" and ans["other_agent"].lower() not in low:
                        raise SystemExit(f"{d['dialogue_id']}/{comp}: third party absent")
                    if comp == "none" and ans["other_agent"].lower() in low:
                        raise SystemExit(f"{d['dialogue_id']}/none: third party leaked")
                    n = len(tok.encode(prompt, add_special_tokens=False))
                    lens.setdefault(f"{access}|{comp}|{fill}", []).append(n)
                    rows.append({"row_id": f"{d['dialogue_id']}__{access}__{comp}__{fill}",
                                 "dialogue_id": d["dialogue_id"], "split": "discovery",
                                 "access": access, "competitor": comp, "filler": fill,
                                 "correct_role": correct_role(access),
                                 "prompt": prompt,
                                 "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                 "candidate_answers": dict(ans)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "dialogues": 120,
                "conditions": len(ACCESS) * len(COMPETITOR) * len(FILLER),
                "access": list(ACCESS), "competitor": list(COMPETITOR), "filler": list(FILLER),
                "correct_role_by_access": {a: correct_role(a) for a in ACCESS},
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "note": "sentiment revision in dialogue; same four-role closed-candidate structure as the spatial probes",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p12_dialogue_sentiment_prereg_20261215.md",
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
            key = f"{b['access']}|{b['competitor']}|{b['filler']}"
            v = per.setdefault(key, {"n": 0, "correct": 0, "w": {}, "tok": []})
            v["n"] += 1
            v["correct"] += win == b["correct_role"]
            v["w"][win] = v["w"].get(win, 0) + 1
            v["tok"].append(r["prompt_token_count"])
        for v in per.values():
            v["accuracy"] = round(v["correct"] / v["n"], 3)
            v["p_reality"] = round(v["w"].get("reality", 0) / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["w"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tok"]) / len(v["tok"]), 1)
            del v["correct"], v["w"], v["tok"]
        out[m] = {"conditions": per}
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
