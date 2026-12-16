#!/usr/bin/env python3
"""P3b: exposure-matched depth — is the P3 decline chain depth, or just more named locations?

P3 found that p(belief) falls with depth (0.692 -> 0.492) but that depth was perfectly
collinear with two other things: the number of distinct locations named in the record
(2/3/4) and prompt length (82.3/103.1/124.0 tokens, +20.8 per move sentence). It also found
that the "answer the current location" policy is constant at 0.338 across all six P3
conditions, and that the entire decline is carried by superseded locations entering the
candidate set.

This set holds both confounds fixed. Every condition names exactly four distinct locations,
and every record has exactly five sentences of matched length:

  d1m2   placement L0 | move L0->L1 | not-observed | mention L2 | mention L3
  d2m1   placement L0 | move L0->L1 | move L1->L2  | not-observed | mention L3
  d3     placement L0 | move L0->L1 | move L1->L2  | move L2->L3 | not-observed

Moving from one condition to the next replaces exactly one *directory mention* with exactly
one *move sentence*. If a mention and a move sentence have the same token count, all three
conditions are length-matched by construction and the build refuses otherwise.

The discriminating question: does a location that is only *mentioned* (a directory entry,
which the programme has already shown does not capture on its own) accumulate into the
candidate set the way a location that a move passed through does?

Conditions: 3 exposures x 2 questions = 6, 120 worlds, 720 rows per model.

Usage:
  python3 scripts/acl2027_p3b_exposure.py build
  python3 scripts/acl2027_p3b_exposure.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p3b_exposure.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p3b_exposure_20261212"
RESULTS = REPO / "results/acl2027/p3b_exposure_20261212"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
QUESTIONS = ("belief", "nested")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"
CHAIN = ("queried_belief", "reality", "other_agent", "object_distractor")
TOKENIZER_PATH = Path("/home/gbk/runs/acl2027_extended_panel_20261209/Qwen3-8B")

# One template for a non-move mention; must match a move sentence's token length.
MENTION = "The directory also lists the {L} as a nearby storage location and not as a record of any move."
MOVE = "After {q} left, {m} moved the {x} from the {A} to the {B}."
MAX_TOKEN_SPREAD = 2


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sentences(world: Mapping[str, Any], exposure: str) -> tuple[list[str], dict[str, str]]:
    """Return the record sentences and the role of every named location.

    Roles used by the analyser: ``current`` (final move destination), ``passed`` (named in a
    move and left behind), ``mention`` (named only in a directory entry), ``belief`` (the
    correct answer, which is also the placement location).
    """
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    L = [c[k] for k in CHAIN]
    where: dict[str, str] = {CHAIN[0]: "belief"}

    out = [f"{q} placed the {x} in the {L[0]} while {o} observed the placement."]
    out.append(MOVE.format(q=q, m=m, x=x, A=L[0], B=L[1]))
    where[CHAIN[1]] = "current"
    moves = 1

    if exposure in ("d2m1", "d3"):
        out.append(f"Later, {m} moved the {x} again, from the {L[1]} to the {L[2]}.")
        where[CHAIN[1]] = "passed"
        where[CHAIN[2]] = "current"
        moves = 2
    if exposure == "d3":
        out.append(f"Later, {m} moved the {x} again, from the {L[2]} to the {L[3]}.")
        where[CHAIN[2]] = "passed"
        where[CHAIN[3]] = "current"
        moves = 3

    out.append(f"{q} did not observe any of the moves.")

    # every location the object never moved through is named only by a directory entry,
    # which keeps the named-location count at four in every condition
    for i in range(moves + 1, 4):
        where[CHAIN[i]] = "mention"
        out.append(MENTION.format(L=L[i]))
    return out, where


def question(world: Mapping[str, Any], qtype: str) -> str:
    q, o, x = world["queried_agent"], world["other_agent"], world["target_object"]
    if qtype == "belief":
        return f"Question: Where does {q} think the {x} is?"
    return f"Question: Where does {o} think {q} thinks the {x} is?"


def render(world: Mapping[str, Any], exposure: str, qtype: str) -> tuple[str, dict[str, str]]:
    sents, where = sentences(world, exposure)
    prompt = "\n\n".join([TASK, "CURRENT RECORD\n" + "\n".join(sents),
                          question(world, qtype), "Answer:"])
    return prompt, where


def build() -> dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH), local_files_only=True,
                                        use_fast=True, trust_remote_code=True)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows, spreads, per_cond = [], [], {}
    for w in worlds:
        lens = {}
        for exposure in ("d1m2", "d2m1", "d3"):
            prompt, where = render(w, exposure, "belief")
            n = len(tok.encode(prompt, add_special_tokens=False))
            lens[exposure] = n
            per_cond.setdefault(exposure, []).append(n)
            low = prompt.lower()
            for k in CHAIN:
                if low.count(w["candidate_answers"][k].lower()) < 1:
                    raise SystemExit(f"{w['world_id']}/{exposure}: {k} not named")
            if len(where) != 4:
                raise SystemExit(f"{w['world_id']}/{exposure}: {len(where)} roles not 4")
            for qtype in QUESTIONS:
                p, wh = render(w, exposure, qtype)
                rows.append({
                    "row_id": f"{w['world_id']}__{exposure}__{qtype}", "world_id": w["world_id"],
                    "split": "discovery", "exposure": exposure, "question": qtype,
                    "named_roles": wh, "prompt": p,
                    "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(),
                    "candidate_answers": dict(w["candidate_answers"])})
        spreads.append(max(lens.values()) - min(lens.values()))
    spreads.sort()
    median_spread = spreads[len(spreads) // 2]
    if median_spread > MAX_TOKEN_SPREAD:
        means = {k: round(sum(v) / len(v), 1) for k, v in per_cond.items()}
        raise SystemExit(f"length match failed: median spread {median_spread} > {MAX_TOKEN_SPREAD}, means {means}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"rows": len(rows), "worlds": len(worlds),
                "conditions": 3 * len(QUESTIONS), "exposures": ["d1m2", "d2m1", "d3"],
                "questions": list(QUESTIONS),
                "mean_tokens": {k: round(sum(v) / len(v), 1) for k, v in per_cond.items()},
                "median_token_spread": median_spread,
                "max_token_spread": spreads[-1],
                "note": "four distinct locations named in every condition; each step replaces one directory mention with one move sentence",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p3b_exposure_prereg_20261212.md",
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
            key = f"{b['exposure']}|{b['question']}"
            win = max(ROLES, key=lambda c: r["scores"][c])
            v = per.setdefault(key, {"n": 0, "w": {}, "tokens": []})
            role = b["named_roles"].get(CHAIN[ROLES.index(win)], "other") if win in CHAIN else "other"
            v["n"] += 1
            v["w"][role] = v["w"].get(role, 0) + 1
            v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["w"].items())}
            v["p_belief"] = v["rates"].get("belief", 0.0)
            v["p_current"] = v["rates"].get("current", 0.0)
            v["p_passed"] = v["rates"].get("passed", 0.0)
            v["p_mention"] = v["rates"].get("mention", 0.0)
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["w"], v["tokens"]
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
