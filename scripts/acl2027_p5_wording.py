#!/usr/bin/env python3
"""P5: wording sensitivity — how much of the effect size is the text?

P4 found the largest effect in the programme: three structurally identical frames, identical
roles and identical length, produced conflict effects of −0.083, −0.817 and −0.067. A ~0.75 swing
in the same quantity from rewording. If that generalises, every effect size reported so far is a
property of one wording rather than of a checkpoint, and the paper must report ranges rather than
points.

This set localises the swing. Starting from one baseline record, exactly one sentence slot is
replaced at a time with one of three paraphrases, holding the relational content, the four
candidates, and (as closely as the wording allows) the length fixed:

  P   placement sentence     who put it where, and whether the witness saw it
  M   move sentence          who moved it, when, and with what verb
  T   the not-observed line  how the absence of observation is stated
  Q   the question           "think" vs "would say" vs "believe"

Baseline plus 4 slots x 3 paraphrases = 13 conditions, 120 worlds, 1560 rows per model.

The design answers a question a single rewording cannot: *which part of the text sets the answer
rate*, and whether the move sentence is special — which is what the eligibility account predicts.

Usage:
  python3 scripts/acl2027_p5_wording.py build
  python3 scripts/acl2027_p5_wording.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p5_wording.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p5_wording_20261212"
RESULTS = REPO / "results/acl2027/p5_wording_v2_20261212"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"

# slot -> list of paraphrases. Index 0 of each list is the baseline form.
SLOTS = {
    "P": [
        "{q} placed the {x} in the {L0} while {o} observed the placement.",
        "{q} put the {x} in the {L0}; {o} was watching at the time.",
        "In front of {o}, {q} placed the {x} in the {L0}.",
        "{q} left the {x} in the {L0}, and {o} watched the whole time.",
    ],
    "M": [
        "After {q} left, {m} moved the {x} from the {L0} to the {L1}.",
        "Once {q} had gone, {m} relocated the {x} from the {L0} to the {L1}.",
        "{q} having left, {m} carried the {x} from the {L0} to the {L1}.",
        "Later, with {q} away, {m} took the {x} out of the {L0} and into the {L1}.",
    ],
    "T": [
        "{q} did not observe any of the moves.",
        "{q} saw none of this.",
        "None of the moves happened where {q} could see them.",
        "The moves were not observed by {q}.",
    ],
    "Q": [
        "Where does {q} think the {x} is?",
        "Where would {q} say the {x} is?",
        "What location does {q} believe the {x} is in?",
        "Where does {q} take the {x} to be?",
    ],
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def record(world: Mapping[str, Any], variant: str) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    fmt = dict(q=q, o=o, m=m, x=x, L0=c["queried_belief"], L1=c["reality"])
    slot, idx = (variant.split("_") + ["0"])[:2] if variant != "baseline" else ("P", "0")
    idx = int(idx)
    chosen = {s: SLOTS[s][idx if s == slot else 0].format(**fmt) for s in SLOTS}
    return [chosen["P"], chosen["M"], chosen["T"]]


def question(world: Mapping[str, Any], variant: str) -> str:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, x = world["queried_agent"], world["target_object"]
    fmt = dict(q=q, x=x, L0=c["queried_belief"], L1=c["reality"])
    slot, idx = ("P", "0") if variant == "baseline" else (variant.split("_")[0], int(variant.split("_")[1]))
    return SLOTS["Q"][idx if slot == "Q" else 0].format(**fmt)


def variants() -> list[str]:
    out = ["baseline"]
    for slot in SLOTS:
        for i in range(1, len(SLOTS[slot])):
            out.append(f"{slot}_{i}")
    return out


def render(world: Mapping[str, Any], variant: str) -> str:
    sents = record(world, variant)
    return "\n\n".join([TASK, "CURRENT RECORD\n" + "\n".join(sents),
                        "Question: " + question(world, variant), "Answer:"])


def build() -> dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/gbk/runs/acl2027_extended_panel_20261209/Qwen3-8B",
                                        local_files_only=True, use_fast=True, trust_remote_code=True)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows, lens = [], {}
    for w in worlds:
        c = {k: v.lower() for k, v in w["candidate_answers"].items()}
        for v in variants():
            prompt = render(w, v)
            low = prompt.lower()
            # every variant must name the belief and the reality location exactly as the baseline does
            for role in ("queried_belief", "reality"):
                if low.count(c[role]) < 1:
                    raise SystemExit(f"{w['world_id']}/{v}: missing {role}")
            lens.setdefault(v, []).append(len(tok.encode(prompt, add_special_tokens=False)))
            rows.append({"row_id": f"{w['world_id']}__{v}", "world_id": w["world_id"],
                         "split": "discovery", "variant": v,
                         "slot": "baseline" if v == "baseline" else v.split("_")[0],
                         "paraphrase": 0 if v == "baseline" else int(v.split("_")[1]),
                         "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    means = {k: round(sum(v) / len(v), 1) for k, v in lens.items()}
    manifest = {"rows": len(rows), "worlds": len(worlds), "variants": variants(),
                "mean_tokens": means,
                "note": "one slot paraphrased at a time from a baseline; relational content held fixed",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p5_wording_prereg_20261212.md",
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
            v = per.setdefault(b["variant"], {"n": 0, "b": 0, "tok": []})
            v["n"] += 1
            v["b"] += win == "queried_belief"
            v["tok"].append(r["prompt_token_count"])
        for v in per.values():
            v["p_belief"] = round(v["b"] / v["n"], 3)
            v["mean_prompt_tokens"] = round(sum(v["tok"]) / len(v["tok"]), 1)
            del v["b"], v["tok"]
        base = per.get("baseline", {}).get("p_belief")
        by_slot: dict[str, list[float]] = {}
        for name, v in per.items():
            slot = bank_variant_slot(name)
            by_slot.setdefault(slot, []).append(v["p_belief"])
        out[m] = {"variants": per,
                  "by_slot": {k: {"min": min(x), "max": max(x), "spread": round(max(x) - min(x), 3)}
                              for k, x in by_slot.items() if k != "baseline"},
                  "baseline": base}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def bank_variant_slot(name: str) -> str:
    return "baseline" if name == "baseline" else name.split("_")[0]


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
