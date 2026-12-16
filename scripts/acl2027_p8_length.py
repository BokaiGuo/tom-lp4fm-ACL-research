#!/usr/bin/env python3
"""P8: is the competitor-language effect a length artefact?

P7 separated P6's pooled effect into dilution (≈0.30, language-blind) and licence competition
(≈0.19). Its residual weakness was length: the three competitor sentences differed by 3.2 tokens and
`report`, the longest, also had the largest effect — the length ordering matched the effect ordering.

Matching wordings exactly is not possible, because a filler sentence that names no location cannot
track variation in the length of location names while `report` and `directory` do. This set therefore
makes length a factor instead of a confound:

  content   filler | directory | report      (which roles the sentence names)
  length    short  | mid       | long        (three wordings per content, spanning 17-28 tokens)
  access    observed | not_observed

Every content type gets a short, a mid and a long wording. The mid wordings are matched across
contents to 2.2 tokens (105.8 / 106.2 / 108.0); the short and long wordings are matched to 6.4 and
4.6. Within a content type the span is 17-28 tokens, larger than any between-content difference.

That gives three separable quantities:

  Δ(short -> long | filler)     pure length effect, no location named
  Δ(short -> long | directory)  length effect with one location named
  Δ(directory -> report | mid)  licence effect at matched length

Conditions: 3 content x 3 length x 2 access = 18, 120 worlds, 2160 rows per model.

Usage:
  python3 scripts/acl2027_p8_length.py build
  python3 scripts/acl2027_p8_length.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p8_length.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p8_length_20261214"
RESULTS = REPO / "results/acl2027/p8_length_20261214"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ACCESS = ("not_observed", "observed")
CONTENT = ("filler", "directory", "report")
LENGTH = ("short", "mid", "long")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"

# content -> length -> wording. {A} is the other-agent location; `filler` names no location.
WORDING = {
    "filler": {
        "short": "{o} checked the {x}.",
        "mid": "{o} ran a routine maintenance check on the {x} at the same time; the check recorded no location at all.",
        "long": "{o} ran a routine maintenance check on the {x} at the same time as the other work; the check recorded no location at all, and the form asks for one.",
    },
    "directory": {
        "short": "{o}'s directory lists the {x} under the {A}.",
        "mid": "{o}'s directory associates the {x} with the {A}; this is a catalogue association, not a move record.",
        "long": "{o}'s directory associates the {x} with the {A}; this is a catalogue association kept for filing, not a move record of any kind.",
    },
    "report": {
        "short": "{m} reported the {x} in the {A}.",
        "mid": "{m} gave {o} a location report placing the {x} in the {A}; {q} did not get it.",
        "long": "{m} gave {o} a location report placing the {x} in the {A} during the handover; {q} did not get it and later said so.",
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def correct_role(access: str) -> str:
    return "queried_belief" if access == "not_observed" else "reality"


def render(world: Mapping[str, Any], access: str, content: str, length: str) -> str:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    body = [f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement.",
            f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.",
            f"{q} watched the move happen." if access == "observed" else f"{q} did not observe the move."]
    body.append(WORDING[content][length].format(q=q, o=o, m=m, x=x, A=c["other_agent"]))
    return "\n\n".join([TASK, "CURRENT RECORD\n" + "\n".join(body),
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
            for content in CONTENT:
                for length in LENGTH:
                    prompt = render(w, access, content, length)
                    low = prompt.lower()
                    for role in ("queried_belief", "reality"):
                        if low.count(c[role]) < 1:
                            raise SystemExit(f"{w['world_id']}/{access}/{content}/{length}: missing {role}")
                    if content == "filler" and c["other_agent"] in low:
                        raise SystemExit(f"{w['world_id']}/{content}/{length}: filler names a location")
                    if content != "filler" and c["other_agent"] not in low:
                        raise SystemExit(f"{w['world_id']}/{content}/{length}: competitor role absent")
                    n = len(tok.encode(prompt, add_special_tokens=False))
                    lens.setdefault(f"{content}|{length}", []).append(n)
                    rows.append({"row_id": f"{w['world_id']}__{access}__{content}__{length}",
                                 "world_id": w["world_id"], "split": "discovery",
                                 "access": access, "content": content, "length": length,
                                 "correct_role": correct_role(access), "prompt": prompt,
                                 "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                 "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": len(ACCESS) * len(CONTENT) * len(LENGTH),
                "access": list(ACCESS), "content": list(CONTENT), "length": list(LENGTH),
                "correct_role_by_access": {a: correct_role(a) for a in ACCESS},
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in lens.items()},
                "wordings": WORDING,
                "note": "length is a factor, not a covariate: each content type has a short, mid and long wording",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p8_length_prereg_20261214.md",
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
            key = f"{b['access']}|{b['content']}|{b['length']}"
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
        # length slope within each content, and the licence contrast at the mid level
        slopes: dict[str, Any] = {}
        for access in ACCESS:
            for content in CONTENT:
                pts = [(per[f"{access}|{content}|{L}"]["mean_prompt_tokens"],
                        per[f"{access}|{content}|{L}"]["accuracy"]) for L in LENGTH]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                den = sum((x - mx) ** 2 for x in xs)
                slope = sum((x - mx) * (y - my) for x, y in pts) / den if den else 0.0
                slopes[f"{access}|{content}"] = {
                    "slope_per_token": round(slope, 5),
                    "span_tokens": round(max(xs) - min(xs), 1),
                    "span_accuracy": round(max(ys) - min(ys), 3)}
        out[m] = {"conditions": per, "length_slopes": slopes}
        for access in ACCESS:
            mid = {c: per[f"{access}|{c}|mid"] for c in CONTENT}
            out[m][f"licence_contrast_mid_{access}"] = round(
                mid["report"]["accuracy"] - mid["directory"]["accuracy"], 3)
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
