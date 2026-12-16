#!/usr/bin/env python3
"""Non-candidate overlap probe: separate candidatehood from lexical overlap.

Protocol: ``docs/research/acl2027_noun_overlap_prereg_20261210.md``.

Conditions (same worlds, same four candidates, same scoring contract):
  std     After {q} left, {m} moved the {x} from the {QB} to the {RE}.   (candidate)
  norec   ... from the {QB}, but the new location was not recorded.      (no destination)
  other   ... from the {QB} to the {OTHER}.   non-candidate, different head noun
  shared  ... from the {QB} to the {SHARED}.  non-candidate, head noun of the RE candidate
each with and without the access sentence T.

`other` and `shared` are both non-candidates of the same shape (adjective + noun), so the
only intended difference is head-noun overlap with the candidate that wins in `std`.

Condition `std` must reproduce the lattice P+M cell byte for byte; asserted at build time.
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

import scripts.acl2027_r1_wording as R1  # noqa: E402

WORLDS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
BANKS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120/candidate_phrase_banks.json"
LATTICE = REPO / "runs/acl2027_source_lattice_pilot_20261126/lattice.jsonl"
OUT = REPO / "runs/acl2027_noun_overlap_probe_20261210"
RESULTS = REPO / "results/acl2027/noun_overlap_probe_20261210"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def head(phrase: str) -> str:
    return phrase.split()[-1].lower()


def phrases_for(world: Mapping[str, Any], vocab: Mapping[str, Sequence[str]], seen: str) -> dict[str, str]:
    c = world["candidate_answers"]
    cands = {v.lower() for v in c.values()}
    heads = {head(v) for v in c.values()}
    used_adjs = {v.split()[0].lower() for v in c.values()}
    shared_head = head(c["reality"])
    shared = other = None
    for adj in vocab["adjectives"]:
        a = adj.lower()
        if a in used_adjs:
            continue
        if shared is None:
            p = f"{a} {shared_head}"
            if p not in cands and p not in seen:
                shared = p
        if other is None:
            for noun in vocab["nouns"]:
                n = noun.lower()
                if n in heads:
                    continue
                p = f"{a} {n}"
                if p not in cands and p not in seen:
                    other = p
                    break
        if shared and other:
            break
    if not (shared and other):
        raise SystemExit(f"{world['world_id']}: no free adjective/noun pair for shared/other")
    return {"shared": shared, "other": other}


def move_sentence(world: Mapping[str, Any], cond: str, ph: Mapping[str, str]) -> str:
    c = world["candidate_answers"]
    q, m, x = world["queried_agent"], world["moving_agent"], world["target_object"]
    if cond == "std":
        return R1.T("a_move", q=q, m=m, x=x, QB=c["queried_belief"], RE=c["reality"])
    if cond == "norec":
        return f"After {q} left, {m} moved the {x} from the {c['queried_belief']}, but the new location was not recorded."
    if cond == "other":
        return f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {ph['other']}."
    if cond == "shared":
        return f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {ph['shared']}."
    raise ValueError(cond)


def render(world: Mapping[str, Any], cond: str, with_tail: bool, ph: Mapping[str, str]) -> str:
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"], x=world["target_object"],
             QB=c["queried_belief"], RE=c["reality"], OA=c["other_agent"], OD=c["object_distractor"])
    lines = [R1.T("a_place", **v), move_sentence(world, cond, ph)]
    if with_tail:
        lines.append(R1.T("a_tail", **v))
    q = "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])
    return "\n\n".join([R1.T("task_line"), "CURRENT RECORD\n" + "\n".join(lines), q, "Answer:"])


def build() -> dict[str, Any]:
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    vocab = json.loads(BANKS.read_text())["banks"]["discovery"]["component_vocabulary"]
    seen = " ".join(r["prompt"].lower() for r in read_jsonl(LATTICE) if not r.get("prior"))
    lattice = {r["row_id"]: r for r in read_jsonl(LATTICE) if not r.get("prior")}
    rows, checked, phrase_log = [], 0, []
    for w in worlds:
        R1.use_world(w)
        ph = phrases_for(w, vocab, seen)
        phrase_log.append({"world_id": w["world_id"], **ph, "reality_head": head(w["candidate_answers"]["reality"])})
        ref = lattice.get(f"{w['world_id']}__M1O0D0T0_target_first")
        if ref is not None:
            if render(w, "std", False, ph) != ref["prompt"]:
                raise SystemExit(f"{w['world_id']}: std does not reproduce the lattice P+M cell")
            checked += 1
        for cond in ("std", "norec", "other", "shared"):
            for tail in (False, True):
                prompt = render(w, cond, tail, ph)
                rows.append({
                    "row_id": f"{w['world_id']}__{cond}{'_T' if tail else ''}",
                    "world_id": w["world_id"], "split": "discovery", "topology": w["topology"],
                    "condition": cond, "tail": tail, "prompt": prompt,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "candidate_answers": dict(w["candidate_answers"]),
                    "shared_phrase": ph["shared"], "other_phrase": ph["other"],
                })
    if checked == 0:
        raise SystemExit("no lattice reference rows; cannot verify std")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (OUT / "phrases.json").write_text(json.dumps(phrase_log, indent=1) + "\n", encoding="utf-8")
    shared_head_match = sum(1 for p in phrase_log if p["shared"].split()[-1] == p["reality_head"])
    manifest = {"rows": len(rows), "worlds": len(worlds), "prompts_per_world": len(rows) // len(worlds),
                "std_matches_lattice": checked,
                "shared_shares_reality_head": f"{shared_head_match}/{len(phrase_log)}",
                "conditions": ["std", "norec", "other", "shared"],
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_noun_overlap_prereg_20261210.md",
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
              "claim_eligible": False, "other_gpu_users_at_load": others, "gpu_memory_fraction": fraction,
              "scoring_contract": "joint_prompt_space_candidate_suffix_v2; raw prompt; microbatch 1"}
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
            key = f"{b['condition']}{'+T' if b['tail'] else ''}"
            winner = max(ROLES, key=lambda c: r["scores"][c])
            per.setdefault(key, {"n": 0, "qb": 0, "winners": {}, "tokens": []})
            per[key]["n"] += 1
            per[key]["qb"] += winner == "queried_belief"
            per[key]["winners"][winner] = per[key]["winners"].get(winner, 0) + 1
            per[key]["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["qb_rate"] = round(v["qb"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["winners"]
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
