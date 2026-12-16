#!/usr/bin/env python3
"""Attention knockout: block one sentence's keys and values at a single layer.

At layer L, the key and value projections of the span's token positions are zeroed,
so no query at that layer can attend to that sentence. Everything else, including the
residual stream, is untouched. This is a minimal, alignment-free intervention,
unlike mean ablation of the representation (see acl2027_followup_arms_verdict_20261127.md).

A neutral-span control (the constant task line) is run with the same protocol on the
same rows. A source effect is only interpretable if it exceeds the control.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.acl2027_span_ablation import BANK, ROLES, failures, layer_list, span_positions  # noqa: E402

OUT = REPO / "results/acl2027/attention_knockout_20261126"
EVIDENCE_CLASS = "real_data_exploratory_mechanistic_pilot"


def scores_with_knockout(model: Any, tok: Any, prompt: str, candidates: Mapping[str, str],
                         positions: Sequence[int], layer: int) -> dict[str, float]:
    """Candidate scores under the contract's suffix scoring, with k/v of ``positions`` zeroed at ``layer``.

    Uses ``joint_terminated_candidate_ids`` exactly as the mainline scorer, so a run with
    ``positions=[]`` reproduces the recorded baseline scores.
    """
    import torch

    from scripts.run_acl2027_fresh_joint_scoring_activations import joint_terminated_candidate_ids

    layers = layer_list(model)
    handles = []
    if positions:
        attn = layers[layer].self_attn
        idx = torch.tensor(list(positions), dtype=torch.long)

        def zero(mod, _inp, out):
            out = out.clone()
            out[:, idx, :] = 0
            return out

        for name in ("k_proj", "v_proj"):
            if hasattr(attn, name):
                handles.append(getattr(attn, name).register_forward_hook(zero))
        if not handles:
            raise RuntimeError(f"layer {layer}: no separate k_proj/v_proj; fused attention not supported")

    device = model.get_input_embeddings().weight.device
    score: dict[str, float] = {}
    try:
        with torch.inference_mode():
            for role in ROLES:
                prompt_ids, suffix = joint_terminated_candidate_ids(tok, prompt, candidates[role])
                full = list(prompt_ids) + list(suffix)
                ids_t = torch.tensor([full], device=device)
                logits = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t),
                               use_cache=False).logits.float()
                tail = logits[0, len(prompt_ids) - 1:, :]
                target = torch.tensor(list(suffix), device=device)
                lp = torch.log_softmax(tail, dim=-1)
                score[role] = float(lp[torch.arange(len(target)), target].sum())
    finally:
        for h in handles:
            h.remove()
    return score


def run(model_id: str, split: str, max_rows: int, spans: Sequence[str]) -> dict[str, Any]:
    import torch

    from scripts import acl2027_source_lattice_pilot as L
    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_gpu_exclusive import other_gpu_users

    rows = failures(model_id, split)[:max_rows]
    out_dir = OUT / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return {"model": model_id, "rows": 0}

    entry = P.panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    others = other_gpu_users()
    model, tok = P.load_model(Path(files["path"]), P.DEFAULT_GPU_MEMORY_FRACTION.get(model_id, 0.97),
                              24, out_dir / "offload")
    n_layers = len(layer_list(model))
    L.R1.configure(None)
    bank = {b["row_id"]: b for b in L.read_jsonl(BANK / "lattice.jsonl")}

    records, started = [], time.time()
    for r in rows:
        world = next(w for w in L.read_jsonl(L.WORLDS) if w["world_id"] == r["world_id"])
        L.R1.use_world(world)
        sents = L.sentences(world)
        sents["TASKLINE"] = L.task_line()
        br = bank[r["row_id"]]
        # In-process baseline with no intervention, so every delta is within one process.
        base = scores_with_knockout(model, tok, br["prompt"], br["candidate_answers"], [], 0)
        base_winner = max(ROLES, key=lambda c: base[c])
        for src in spans:
            if src in ("O", "D", "T") and not r.get(src):
                continue
            pos = span_positions(tok, br["prompt"], sents[src])
            if not pos:
                records.append({"row_id": r["row_id"], "span": src, "status": "span not found"})
                continue
            for layer in range(n_layers):
                sc = scores_with_knockout(model, tok, br["prompt"], br["candidate_answers"], pos, layer)
                winner = max(ROLES, key=lambda c: sc[c])
                records.append({"row_id": r["row_id"], "span": src, "layer": layer,
                                "winner": winner, "restored": winner == "queried_belief",
                                "margin": sc["queried_belief"] - sc[base_winner],
                                "scores": {k: round(v, 4) for k, v in sc.items()},
                                "baseline_winner": base_winner,
                                "baseline_scores": {k: round(v, 4) for k, v in base.items()}})
            (out_dir / "knockout.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    report = {"model": model_id, "split": split, "rows": len(rows), "layers": n_layers,
              "spans": list(spans), "records": len(records), "evidence_class": EVIDENCE_CLASS,
              "claim_eligible": False, "other_gpu_users_at_load": others,
              "seconds": round(time.time() - started, 1)}
    (out_dir / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze(models: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}
    for m in models:
        path = OUT / m / "knockout.jsonl"
        if not path.is_file():
            out[m] = {"status": "not run"}
            continue
        recs = [r for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip()) if "layer" in r]
        per = {}
        for span in sorted({r["span"] for r in recs}):
            sub = [r for r in recs if r["span"] == span]
            n = max(r["layer"] for r in sub) + 1
            rate = [sum(r["restored"] for r in sub if r["layer"] == k) / max(1, sum(1 for r in sub if r["layer"] == k))
                    for k in range(n)]
            drop = [sum(r["scores"]["queried_belief"] - r["baseline_scores"]["queried_belief"]
                        for r in sub if r["layer"] == k) / max(1, sum(1 for r in sub if r["layer"] == k))
                    for k in range(n)]
            per[span] = {"restore_rate_by_layer": [round(x, 3) for x in rate],
                         "mean_belief_delta_by_layer": [round(x, 3) for x in drop],
                         "peak_restore": round(max(rate), 3), "peak_layer": int(max(range(n), key=lambda k: rate[k])),
                         "mean_restore": round(sum(rate) / n, 3)}
        out[m] = per
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model-analysis-id", required=True)
    r.add_argument("--split", default="discovery")
    r.add_argument("--max-rows", type=int, default=10)
    r.add_argument("--spans", nargs="+", default=["O", "D", "TASKLINE"])
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "run":
        print(json.dumps(run(args.model_analysis_id, args.split, args.max_rows, args.spans), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
