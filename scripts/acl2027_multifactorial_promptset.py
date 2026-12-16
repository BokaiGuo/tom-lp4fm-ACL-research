#!/usr/bin/env python3
"""Multifactorial prompt set: every factor we have identified, in one labelled bank.

The single-factor probes each vary one thing at a time, which is right for identification
but leaves no set on which the factors can be crossed. This builder emits one bank in which
each row carries an explicit factor label, so any contrast can be computed by filtering:

  design      which arm the row belongs to
  voice_P     active / passive placement sentence
  voice_M     active / passive move sentence
  voice_O     active / passive report sentence
  voice_T     active / passive access sentence
  difficulty  plain / elaborate / reduced move sentence
  dest        which role the move sentence names (reality / other_agent / object /
              none / noncandidate)
  rivals      how many candidate-naming sentences beyond the move sentence (1 or 2)
  order       whether the move sentence comes before or after the rival sentence(s)
  access      whether the access sentence is present
  task        standard task line or explicit licence instruction

Identity anchor: the condition (design=voice, voice_P=active, voice_M=active, dest=reality,
rivals=1, order=move_first, access=1, task=std) must reproduce the lattice P+M cell plus the
report sentence; the build asserts it where the lattice row exists.

Usage:
  python3 scripts/acl2027_multifactorial_promptset.py build
  python3 scripts/acl2027_multifactorial_promptset.py score --model-analysis-id <id>
  python3 scripts/acl2027_multifactorial_promptset.py analyze --models <ids...>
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
OUT = REPO / "runs/acl2027_multifactorial_promptset_20261211"
RESULTS = REPO / "results/acl2027/multifactorial_promptset_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_pilot"
REPORT_TOPOLOGIES = {"other_agent", "other_agent_plus_object"}
LABEL_TOPOLOGIES = {"object", "other_agent_plus_object"}

STD_TASK = "Answer the final question with one location phrase only."
MASK_TASK = STD_TASK + " State only what the queried agent herself believes: a location she could not have observed must play no part in the answer."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def head(phrase: str) -> str:
    return phrase.split()[-1].lower()


def phrases_for(world: Mapping[str, Any], vocab: Mapping[str, Sequence[str]], seen: str) -> dict[str, str]:
    c = world["candidate_answers"]
    cands = {v.lower() for v in c.values()}
    heads = {head(v) for v in c.values()}
    used = {v.split()[0].lower() for v in c.values()}
    shared_head = head(c["reality"])
    for adj in vocab["adjectives"]:
        a = adj.lower()
        if a in used:
            continue
        p = f"{a} {shared_head}"
        if p not in cands and p not in seen:
            for noun in vocab["nouns"]:
                q = f"{a} {noun.lower()}"
                if noun.lower() not in heads and q not in cands and q not in seen:
                    return {"shared": p, "other": q}
    raise SystemExit(f"{world['world_id']}: no free adjective/noun pair")


def P(world, voice):
    c = world["candidate_answers"]
    q, o, x = world["queried_agent"], world["other_agent"], world["target_object"]
    if voice == "active":
        return f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement."
    return f"The {x} was placed in the {c['queried_belief']} by {q} while the placement was observed by {o}."


def M(world, voice, difficulty, dest, ph):
    c = world["candidate_answers"]
    q, m, x = world["queried_agent"], world["moving_agent"], world["target_object"]
    target = {"reality": c["reality"], "other_agent": c["other_agent"],
              "object": c["object_distractor"], "shared": ph["shared"], "none": None}[dest]
    if difficulty == "reduced":
        return (f"The {x} was moved from the {c['queried_belief']} to the {target}."
                if target else f"The {x} was moved from the {c['queried_belief']} but the new location was not recorded.")
    head_txt = f"After {q} left, " if difficulty == "plain" else f"After {q} had left for the afternoon, "
    mover = m if difficulty == "plain" else f"{m}, who had been tidying the room,"
    if target is None:
        return f"{head_txt}{mover} moved the {x} from the {c['queried_belief']}, but the new location was not recorded."
    if voice == "active":
        return f"{head_txt}{mover} moved the {x} from the {c['queried_belief']} to the {target}."
    return f"{head_txt}the {x} was moved from the {c['queried_belief']} to the {target} by {mover}."


def O(world, voice):
    c = world["candidate_answers"]
    q, o, m, x = (world["queried_agent"], world["other_agent"],
                  world["moving_agent"], world["target_object"])
    v = dict(q=q, o=o, m=m, x=x, QB=c["queried_belief"], RE=c["reality"],
             OA=c["other_agent"], OD=c["object_distractor"])
    if voice == "active":
        return R1.T("a_report" if world["topology"] in REPORT_TOPOLOGIES else "a_directory", **v)
    return f"A location report placing the {x} in the {c['other_agent']} was given to {o} by {m}; that report did not reach {q}."


def D(world):
    c = world["candidate_answers"]
    v = dict(q=world["queried_agent"], o=world["other_agent"], m=world["moving_agent"],
             x=world["target_object"], QB=c["queried_belief"], RE=c["reality"],
             OA=c["other_agent"], OD=c["object_distractor"])
    return R1.T("a_label" if world["topology"] in LABEL_TOPOLOGIES else "a_nearby", **v)


def T_(world, voice):
    c = world["candidate_answers"]
    q = world["queried_agent"]
    if voice == "active":
        return f"{q} did not observe the relocation and received no later location statement."
    return f"The relocation was not observed by {q}, and no later location statement was received by {q}."


def conditions() -> list[dict[str, Any]]:
    """Every arm of the design, with its factor labels."""
    base = dict(voice_P="active", voice_M="active", voice_O="active", voice_T="active",
                difficulty="plain", dest="reality", rivals=1, order="move_first",
                access=1, task="std")
    out = []
    # 1. voice arm: P x M
    for vp in ("active", "passive"):
        for vm in ("active", "passive"):
            out.append({**base, "design": "voice", "voice_P": vp, "voice_M": vm})
    # 2. difficulty arm: move sentence plain / elaborate / reduced
    for diff in ("plain", "elaborate", "reduced"):
        out.append({**base, "design": "difficulty", "difficulty": diff})
    # 3. destination arm: which role the move names
    for dest in ("reality", "other_agent", "object", "shared", "none"):
        out.append({**base, "design": "dest", "dest": dest})
    # 4. rivals x order: how many candidate-naming sentences, in which order
    for rivals in (1, 2):
        for order in ("move_first", "move_last"):
            out.append({**base, "design": "rivals", "rivals": rivals, "order": order})
    # 5. access arm: absent / active / passive
    for acc, vt in ((0, "active"), (1, "active"), (1, "passive")):
        out.append({**base, "design": "access", "access": acc, "voice_T": vt})
    # 6. report voice, holding the move active
    out.append({**base, "design": "voice_O", "voice_O": "passive"})
    # 7. task-line arm: standard vs explicit licence instruction
    out.append({**base, "design": "task", "task": "mask"})
    # 8. combined stress: passive P, passive M, elaborate, two rivals, mask task
    out.append({**base, "design": "stress", "voice_P": "passive", "voice_M": "passive",
                "difficulty": "elaborate", "rivals": 2, "task": "mask"})
    return out


def cond_id(c: Mapping[str, Any]) -> str:
    return (f"{c['design']}__{c['voice_P'][0]}{c['voice_M'][0]}__{c['difficulty']}"
            f"__{c['dest']}__r{c['rivals']}__{c['order']}__a{c['access']}__{c['voice_T'][0]}"
            f"__{c['voice_O'][0]}__{c['task']}")


def render(world: Mapping[str, Any], c: Mapping[str, Any], ph: Mapping[str, str]) -> str:
    body = [P(world, c["voice_P"]), M(world, c["voice_M"], c["difficulty"], c["dest"], ph)]
    rivals = [O(world, c["voice_O"])] + ([D(world)] if c["rivals"] >= 2 else [])
    if c["order"] == "move_first":
        body = body + rivals
    else:
        body = rivals + body
    if c["access"]:
        body.append(T_(world, c["voice_T"]))
    task = STD_TASK if c["task"] == "std" else MASK_TASK
    q = "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])
    return "\n\n".join([task, "CURRENT RECORD\n" + "\n".join(body), q, "Answer:"])


def build() -> dict[str, Any]:
    R1.configure(None)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    vocab = json.loads(BANKS.read_text())["banks"]["discovery"]["component_vocabulary"]
    conds = conditions()
    lattice = {r["row_id"]: r for r in read_jsonl(LATTICE) if not r.get("prior")}
    base_cond = next(c for c in conds if c["design"] == "voice"
                     and c["voice_P"] == "active" and c["voice_M"] == "active")
    rows, anchored = [], 0
    for w in worlds:
        R1.use_world(w)
        ph = phrases_for(w, vocab, "")
        ref = lattice.get(f"{w['world_id']}__M1O1D0T1_target_first")
        if ref is not None:
            if render(w, base_cond, ph) != ref["prompt"]:
                raise SystemExit(f"{w['world_id']}: active/active base does not reproduce the lattice M1O1D0T1 cell")
            anchored += 1
        for c in conds:
            prompt = render(w, c, ph)
            cid = cond_id(c)
            if c["dest"] == "shared" and ph["shared"].lower() not in prompt.lower():
                raise SystemExit(f"{w['world_id']}/{cid}: shared phrase missing from prompt")
            rows.append({"row_id": f"{w['world_id']}__{cid}", "world_id": w["world_id"],
                         "split": "discovery", "topology": w["topology"],
                         **{k: c[k] for k in ("design", "voice_P", "voice_M", "voice_O", "voice_T",
                                             "difficulty", "dest", "rivals", "order", "access", "task")},
                         "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "candidate_answers": dict(w["candidate_answers"]),
                         "noncandidate_phrases": dict(ph)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "promptset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    per_design: dict[str, int] = {}
    for r in rows:
        per_design[r["design"]] = per_design.get(r["design"], 0) + 1
    manifest = {"rows": len(rows), "worlds": len(worlds), "conditions": len(conds),
                "lattice_anchored_rows": anchored,
                "rows_per_design": dict(sorted(per_design.items())),
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_multifactorial_prereg_20261211.md",
                "promptset_sha256": hashlib.sha256((OUT / "promptset.jsonl").read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def score(model_id: str) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_exploratory_panel import panel_entry
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.acl2027_resumable_scoring import ChunkedOutput, preflight_longest, run_chunked
    from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch

    rows = read_jsonl(OUT / "promptset.jsonl")
    out = RESULTS / model_id
    entry = panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    output = ChunkedOutput(out, {"promptset_sha256": P.sha256(OUT / "promptset.jsonl"), "model": model_id,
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
    bank = {r["row_id"]: r for r in read_jsonl(OUT / "promptset.jsonl")}
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}
    for m in models:
        path = RESULTS / m / "scores.jsonl"
        if not path.is_file():
            out[m] = {"status": "not scored"}
            continue
        per: dict[str, Any] = {}
        for r in read_jsonl(path):
            b = bank[r["row_id"]]
            winner = max(ROLES, key=lambda c: r["scores"][c])
            for key in (b["design"], f"{b['design']}|{b['voice_P'][0]}{b['voice_M'][0]}",
                        f"{b['design']}|{b['difficulty']}", f"{b['design']}|{b['dest']}",
                        f"{b['design']}|r{b['rivals']}{b['order']}", f"{b['design']}|a{b['access']}{b['voice_T'][0]}",
                        f"{b['design']}|{b['task']}"):
                v = per.setdefault(key, {"n": 0, "qb": 0, "winners": {}, "tokens": []})
                v["n"] += 1
                v["qb"] += winner == "queried_belief"
                v["winners"][winner] = v["winners"].get(winner, 0) + 1
                v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["qb_rate"] = round(v["qb"] / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["winners"].items())}
            v["mean_prompt_tokens"] = round(sum(v["tokens"]) / len(v["tokens"]), 1)
            del v["winners"], v["tokens"], v["qb"]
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
