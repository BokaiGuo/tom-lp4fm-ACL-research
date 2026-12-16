#!/usr/bin/env python3
"""Generation sentinel for the ToM arm: does free generation agree with the suffix scorer?

Every ToM result in this programme is a suffix log-probability read-out: the four candidate
strings are appended to ``Answer:`` and the highest summed log-probability wins. The model
never writes an answer. This script asks whether that read-out matches what the model
actually generates when it is allowed to answer freely, on the same prompts.

For each selected lattice cell it greedy-decodes 16 tokens, maps the output to a candidate
(longest surface match), and classifies output that maps to nothing as either
``echo_context`` (a span copied from the prompt — a selection failure) or ``gibberish``
(no shared span — a decoding failure), using the same taxonomy as the cross-task arm.

Reported per model and cell:
  * generation accuracy — generated candidate == queried_belief
  * log-prob accuracy    — argmax of the suffix scores == queried_belief
  * agreement            — generation candidate == log-prob winner
  * echo / gibberish rates

Protocol reference: R4 in ``acl2027_behavioral_mainline_protocol_20261122.md`` sets the
agreement threshold at 0.80; below that, suffix-scored results for that checkpoint are
labelled logit-readout-specific.

Usage:
  python3 scripts/acl2027_generation_sentinel.py score --model-analysis-id qwen25_7b_instruct
  python3 scripts/acl2027_generation_sentinel.py analyze --models <ids...>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LATTICE = REPO / "runs/acl2027_source_lattice_pilot_20261126/lattice.jsonl"
SCORES = REPO / "results/acl2027/source_lattice_pilot_20261126"
OUT = REPO / "results/acl2027/generation_sentinel_20261211"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
CELLS = {"placement_only": "M0O0D0T0", "plus_move": "M1O0D0T0", "full_record": "M1O1D1T1"}
EVIDENCE_CLASS = "real_data_exploratory_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def select_rows() -> dict[str, list[dict[str, Any]]]:
    rows = {k: [] for k in CELLS}
    for r in read_jsonl(LATTICE):
        if r.get("prior") or r["split"] != "discovery" or r["order"] != "target_first":
            continue
        for name, tag in CELLS.items():
            if r["row_id"].endswith(f"{tag}_target_first"):
                rows[name].append(r)
    return rows


def score(model_id: str) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_crosstask_heuristics import generate
    from scripts.acl2027_exploratory_panel import panel_entry
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch

    sel = select_rows()
    flat = [r for name in CELLS for r in sel[name]]
    out_dir = OUT / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    others = other_gpu_users()
    fraction = {**P.DEFAULT_GPU_MEMORY_FRACTION, "qwen3_8b_instruct": 0.85}.get(model_id, 0.97)
    model, tok = P.load_model(Path(files["path"]), fraction, 24, out_dir / "offload")

    recs = []
    with torch.inference_mode():
        for r in flat:
            text = generate(model, tok, r["prompt"])
            # suffix scores are computed here as well, so the comparison does not depend on a
            # stored lattice run (post-freeze checkpoints have none)
            sc, _, _, n = score_candidate_batch(model, tok, [{**r, "cell_id": r["row_id"]}])
            low = text.lower()
            hits = [(low.find(v.lower()), -len(v), role) for role, v in r["candidate_answers"].items()
                    if v.lower() in low]
            gen_role = min(hits)[2] if hits else None
            recs.append({"row_id": r["row_id"], "world_id": r["world_id"], "text": text,
                         "gen_role": gen_role, "candidates": dict(r["candidate_answers"]),
                         "scores": sc[0], "prompt_token_count": n[0]})
    (out_dir / "generations.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs), encoding="utf-8")
    report = {"model": model_id, "rows": len(recs), "evidence_class": EVIDENCE_CLASS,
              "claim_eligible": False, "other_gpu_users_at_load": others,
              "decoding": {"strategy": "greedy", "max_new_tokens": 16, "chat_template": False}}
    (out_dir / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze(models: Sequence[str]) -> dict[str, Any]:
    from scripts.acl2027_crosstask_v2 import classify_output

    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
                           "agreement_threshold": 0.80,
                           "note": "R4: below 0.80 agreement the suffix-scored results are logit-readout-specific"}
    for m in models:
        path = OUT / m / "generations.jsonl"
        lp_path = SCORES / m / "scores.jsonl"
        if not path.is_file():
            out[m] = {"status": "not scored"}
            continue
        gen = {r["row_id"]: r for r in read_jsonl(path)}
        lp = {r["row_id"]: r for r in read_jsonl(lp_path)} if lp_path.is_file() else {}
        per: dict[str, Any] = {}
        for cell, tag in CELLS.items():
            rows = [r for r in gen.values() if r["row_id"].endswith(f"{tag}_target_first")]
            n = len(rows)
            if not n:
                continue
            correct_gen = correct_lp = agree = 0
            lp_available = False
            classes: dict[str, int] = defaultdict(int)
            for r in rows:
                cands = {k: v for k, v in r["candidates"].items()}
                cls = classify_output(r["text"], list(cands.values()), None,
                                      "CURRENT RECORD\n" + " ".join(cands.values()))
                classes[cls["class"]] += 1
                gen_role = r["gen_role"]
                correct_gen += gen_role == "queried_belief"
                # prefer scores computed in the same run; fall back to a stored lattice run
                s = r.get("scores") or (lp.get(r["row_id"], {}) or {}).get("scores")
                if s:
                    win = max(ROLES, key=lambda c: s[c])
                    agree += gen_role == win
                    correct_lp += win == "queried_belief"
                    lp_available = True
            per[cell] = {"rows": n,
                         "generation_accuracy": round(correct_gen / n, 3),
                         "logprob_accuracy": round(correct_lp / n, 3) if lp_available else None,
                         "agreement": round(agree / n, 3) if lp_available else None,
                         "output_classes": dict(sorted(classes.items())),
                         "echo_rate": round(classes["echo_context"] / n, 3),
                         "gibberish_rate": round(classes["gibberish"] / n, 3)}
        out[m] = per
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model-analysis-id", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    if args.cmd == "score":
        print(json.dumps(score(args.model_analysis_id), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
