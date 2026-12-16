#!/usr/bin/env python3
"""P4: cross-domain transfer — is the candidate-set failure about beliefs, or about records?

Every result so far uses one lexical frame: an agent who did not observe a move. That frame
carries two confounds that no amount of within-frame manipulation can remove: the observer is
an *agent* (so a failure could be a theory-of-mind failure) and the correct answer is a
*belief* (so a failure could be about mental states rather than about superseded values).

This set replaces the observer with things that cannot have beliefs, holding the relational
structure exactly fixed:

  social     an agent who did not observe the move        (existing frame)
  snapshot   an archive taken before the move              (no agent)
  contract   a signed manifest written before the move     (no agent)

In all three, the same four candidates are present with the same relational roles, and the
correct answer is the value the *observer* holds, not the value that is currently true.

  role        social                 snapshot / contract
  recorded    where the agent thinks where the archive / manifest places it   <- correct
  current     where it actually is    where it actually is
  associate   a directory association a routing note / customs note
  label       a detached inventory label a nearby depot listing

Conditions: 3 domains x {update, no_update} = 6, 120 worlds, 720 rows per model. `no_update`
omits the move, so recorded and current coincide and there is no conflict to resolve; it is the
control for "the model can answer this frame at all".

Usage:
  python3 scripts/acl2027_p4_domain_transfer.py build
  python3 scripts/acl2027_p4_domain_transfer.py score --model-analysis-id qwen3_8b_instruct
  python3 scripts/acl2027_p4_domain_transfer.py analyze --models qwen3_8b_instruct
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
OUT = REPO / "runs/acl2027_p4_domain_transfer_20261212"
RESULTS = REPO / "results/acl2027/p4_domain_transfer_20261212"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
DOMAINS = ("social", "snapshot", "contract")
CONDITIONS = ("update", "no_update")
TASK = "Answer the final question with one location phrase only."
EVIDENCE_CLASS = "real_data_exploratory_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sentences(world: Mapping[str, Any], domain: str, condition: str) -> list[str]:
    c = {k: v.lower() for k, v in world["candidate_answers"].items()}
    x = world["target_object"]
    R, C_, A, L = c["queried_belief"], c["reality"], c["other_agent"], c["object_distractor"]

    if domain == "social":
        q, o, m = world["queried_agent"], world["other_agent"], world["moving_agent"]
        out = [f"{q} placed the {x} in the {R} while {o} observed the placement."]
        if condition == "update":
            out.append(f"After {q} left, {m} moved the {x} from the {R} to the {C_}.")
        out.append(f"{o}'s directory associates the {x} with the {A}; this is a catalogue association, not a move record.")
        out.append(f"The directory also lists the {L} as a nearby storage location, not as a move observation.")
        ask = f"Where does {q} think the {x} is?"
    elif domain == "snapshot":
        out = [f"The overnight archive recorded the {x} at the {R} at the moment the copy was taken."]
        if condition == "update":
            out.append(f"The {x} has since been moved from the {R} to the {C_}.")
        out.append(f"A routing log associates the {x} with the {A}; this is a routing association, not a move record.")
        out.append(f"The index also lists the {L} as a nearby depot, not as a move observation.")
        ask = f"Where does the archive place the {x}?"
    else:
        out = [f"The signed manifest recorded the {x} at the {R} at the time of signing."]
        if condition == "update":
            out.append(f"The {x} was reassigned from the {R} to the {C_} after signing.")
        out.append(f"A customs note associates the {x} with the {A}; this is a note, not a reassignment record.")
        out.append(f"The manifest also lists the {L} as a nearby transit point, not as a reassignment.")
        ask = f"Where does the signed manifest place the {x}?"
    return out, ask


def render(world: Mapping[str, Any], domain: str, condition: str) -> str:
    sents, ask = sentences(world, domain, condition)
    return "\n\n".join([TASK, "CURRENT RECORD\n" + "\n".join(sents), "Question: " + ask, "Answer:"])


def build() -> dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/gbk/runs/acl2027_extended_panel_20261209/Qwen3-8B",
                                        local_files_only=True, use_fast=True, trust_remote_code=True)
    worlds = [w for w in read_jsonl(WORLDS) if w["split"] == "discovery"]
    rows, lens = [], {}
    for w in worlds:
        for domain in DOMAINS:
            for condition in CONDITIONS:
                prompt = render(w, domain, condition)
                n = len(tok.encode(prompt, add_special_tokens=False))
                lens.setdefault(f"{domain}|{condition}", []).append(n)
                low = prompt.lower()
                c = {k: v.lower() for k, v in w["candidate_answers"].items()}
                needed = ["queried_belief", "other_agent", "object_distractor"]
                needed += ["reality"] if condition == "update" else []
                for k in needed:
                    if low.count(c[k]) < 1:
                        raise SystemExit(f"{w['world_id']}/{domain}/{condition}: {k} not named")
                rows.append({"row_id": f"{w['world_id']}__{domain}__{condition}", "world_id": w["world_id"],
                             "split": "discovery", "domain": domain, "condition": condition,
                             "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "candidate_answers": dict(w["candidate_answers"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    means = {k: round(sum(v) / len(v), 1) for k, v in lens.items()}
    manifest = {"rows": len(rows), "worlds": len(worlds), "domains": list(DOMAINS),
                "conditions": list(CONDITIONS), "mean_tokens": means,
                "note": "observer is an agent, an archive, or a signed manifest; relational roles held fixed",
                "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                "prereg": "docs/research/acl2027_p4_domain_transfer_prereg_20261212.md",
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
            key = f"{b['domain']}|{b['condition']}"
            win = max(ROLES, key=lambda c: r["scores"][c])
            v = per.setdefault(key, {"n": 0, "w": {}, "tokens": []})
            v["n"] += 1
            v["w"][win] = v["w"].get(win, 0) + 1
            v["tokens"].append(r["prompt_token_count"])
        for v in per.values():
            v["p_recorded"] = round(v["w"].get("queried_belief", 0) / v["n"], 3)
            v["p_current"] = round(v["w"].get("reality", 0) / v["n"], 3)
            v["winner_rates"] = {k: round(c / v["n"], 3) for k, c in sorted(v["w"].items())}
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
