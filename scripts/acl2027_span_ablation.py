#!/usr/bin/env python3
"""Span ablation: at which layer does a source sentence start controlling the answer?

For each row where the model answers a source question correctly but then picks the
wrong source for the belief question, remove one source sentence's representation
from the residual stream at a single layer and read the final logits.

Ablation is mean ablation: at layer L, the hidden states of the sentence's token
positions are replaced by the mean hidden state of the remaining positions at that
layer. Applied to one layer at a time.

Two outcomes per (row, source, layer):
  restored  the belief answer becomes the argmax (the source was driving the error)
  changed   the argmax changes to some other source
A source whose ablation restores the belief answer only in early layers is
represented early and used late; one that restores it only in late layers is
being read out at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LATTICE = REPO / "results/acl2027/source_lattice_pilot_20261126"
BANK = REPO / "runs/acl2027_source_lattice_pilot_20261126"
OUT = REPO / "results/acl2027/span_ablation_20261126"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
EVIDENCE_CLASS = "real_data_exploratory_mechanistic_pilot"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------ failures


def failures(model_id: str, split: str = "discovery") -> list[dict[str, Any]]:
    """Rows where the belief question is answered correctly in isolation but wrong on the record."""
    base = LATTICE if split == "discovery" else LATTICE / split
    lat = {r["row_id"]: r for r in read_jsonl(base / model_id / "scores.jsonl")}
    oracle = {r["row_id"]: r for r in read_jsonl(base / "oracle" / model_id / "scores.jsonl")}
    bank_dir = BANK if split == "discovery" else BANK / split
    bank = {r["row_id"]: r for r in read_jsonl(bank_dir / "lattice.jsonl")}
    out = []
    for row_id, lat_row in lat.items():
        b = bank.get(row_id)
        if b is None or b.get("prior"):
            continue
        key = f"{b['world_id']}__oracle_queried_belief_{b['order']}"
        o = oracle.get(key)
        if o is None:
            continue
        asked_ok = max(ROLES, key=lambda c: o["scores"][c]) == "queried_belief"
        picked = max(ROLES, key=lambda c: lat_row["scores"][c])
        if asked_ok and picked != "queried_belief":
            out.append({"row_id": row_id, "world_id": b["world_id"], "order": b["order"],
                        "picked": picked, "margin": lat_row["scores"][picked] - lat_row["scores"]["queried_belief"],
                        "scores": lat_row["scores"], "M": b.get("M"), "O": b.get("O"),
                        "D": b.get("D"), "T": b.get("T")})
    return out


# ------------------------------------------------------------------ ablation


def layer_list(model: Any) -> list[Any]:
    for attr in ("model.layers", "transformer.h", "model.decoder.layers", "gpt_neox.layers"):
        obj = model
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
            if hasattr(obj, "__len__") and len(obj) > 0:
                return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("cannot locate decoder layers for this architecture")


def span_positions(tok: Any, prompt: str, sentence: str) -> list[int] | None:
    """Token positions of ``sentence`` inside ``prompt``; None if it does not appear verbatim."""
    idx = prompt.find(sentence)
    if idx < 0:
        return None
    prefix, span = prompt[:idx], prompt[idx:idx + len(sentence)]
    ids = tok.encode(prompt, add_special_tokens=False)
    start = len(tok.encode(prefix, add_special_tokens=False))
    n = len(tok.encode(span, add_special_tokens=False))
    # Guard against boundary effects on either side.
    if len(tok.encode(prefix + span, add_special_tokens=False)) != start + n:
        return None
    return list(range(start, min(start + n, len(ids))))


def score_with_ablation(model: Any, tok: Any, row: Mapping[str, Any], candidates: Mapping[str, str],
                        positions: Sequence[int], layer_index: int) -> dict[str, float]:
    """Forward pass with the given positions mean-ablated at ``layer_index``; returns candidate scores."""
    import torch
    from scripts.run_acl2027_fresh_joint_scoring_activations import joint_terminated_candidate_ids

    layers = layer_list(model)
    captured: dict[str, Any] = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        keep = [i for i in range(hidden.shape[1]) if i not in set(positions)]
        mean = hidden[0, keep, :].mean(dim=0, keepdim=True) if keep else torch.zeros_like(hidden[0, :1, :])
        patched = hidden.clone()
        patched[0, list(positions), :] = mean
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    device = model.get_input_embeddings().weight.device
    prompt = str(row["prompt"])
    ids = tok.encode(prompt, add_special_tokens=False)
    score: dict[str, float] = {}
    handle = layers[layer_index].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            for role in ROLES:
                cand = candidates[role]
                full = tok.encode(prompt + cand + "\n", add_special_tokens=False)
                ids_t = torch.tensor([full], device=device)
                logits = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t),
                               use_cache=False).logits.float()
                tail = logits[0, len(ids) - 1:, :]
                target = torch.tensor(full[len(ids):], device=device)
                lp = torch.log_softmax(tail, dim=-1)
                score[role] = float(lp[torch.arange(len(target)), target].sum())
    finally:
        handle.remove()
    return score


def run(model_id: str, split: str, max_rows: int, sources: Sequence[str]) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts import acl2027_source_lattice_pilot as L
    from scripts.acl2027_gpu_exclusive import other_gpu_users

    out_dir = OUT / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = failures(model_id, split)[:max_rows]
    if not rows:
        return {"model": model_id, "rows": 0, "status": "no arbitration failures"}

    entry = P.panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    others = other_gpu_users()
    model, tok = P.load_model(Path(files["path"]), P.DEFAULT_GPU_MEMORY_FRACTION.get(model_id, 0.97),
                              24, out_dir / "offload")
    n_layers = len(layer_list(model))
    L.R1.configure(None)

    records = []
    started = time.time()
    with torch.inference_mode():
        for r in rows:
            world = next(w for w in L.read_jsonl(L.WORLDS) if w["world_id"] == r["world_id"])
            L.R1.use_world(world)
            bank_row = next(b for b in L.read_jsonl(BANK / "lattice.jsonl") if b["row_id"] == r["row_id"])
            sents = L.sentences(world)
            sents["TASKLINE"] = L.task_line()  # length-matched neutral control span
            for src in sources:
                if src in ("O", "D", "T") and not r.get(src):
                    continue  # sentence absent in this row; nothing to ablate
                if src == "M" and not r.get("M"):
                    continue
                pos = span_positions(tok, bank_row["prompt"], sents[src])
                if not pos:
                    records.append({"row_id": r["row_id"], "source": src, "status": "span not found"})
                    continue
                for layer in range(n_layers):
                    sc = score_with_ablation(model, tok, bank_row, bank_row["candidate_answers"], pos, layer)
                    winner = max(ROLES, key=lambda c: sc[c])
                    records.append({"row_id": r["row_id"], "source": src, "layer": layer,
                                    "winner": winner, "restored": winner == "queried_belief",
                                    "changed": winner != r["picked"],
                                    "margin": sc["queried_belief"] - sc[r["picked"]],
                                    "scores": {k: round(v, 4) for k, v in sc.items()},
                                    "baseline_scores": {k: round(v, 4) for k, v in r["scores"].items()},
                                    "baseline_winner": r["picked"]})
                (out_dir / "ablation.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    report = {"model": model_id, "split": split, "rows_ablated": len(rows), "layers": n_layers,
              "sources": list(sources), "records": len(records), "evidence_class": EVIDENCE_CLASS,
              "claim_eligible": False, "other_gpu_users_at_load": others,
              "seconds": round(time.time() - started, 1)}
    (out_dir / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze(models: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}
    for m in models:
        path = OUT / m / "ablation.jsonl"
        if not path.is_file():
            out[m] = {"status": "not run"}
            continue
        recs = [r for r in read_jsonl(path) if "layer" in r]
        per = {}
        for src in sorted({r["source"] for r in recs}):
            sub = [r for r in recs if r["source"] == src]
            n_layers = max(r["layer"] for r in sub) + 1
            restore = [sum(r["restored"] for r in sub if r["layer"] == k) / max(1, sum(1 for r in sub if r["layer"] == k))
                       for k in range(n_layers)]
            per[src] = {"restore_rate_by_layer": [round(x, 3) for x in restore],
                        "first_layer_restoring": next((k for k, x in enumerate(restore) if x > 0), None),
                        "peak_restore_rate": round(max(restore), 3),
                        "peak_layer": int(max(range(n_layers), key=lambda k: restore[k])),
                        "mean_restore": round(sum(restore) / n_layers, 3)}
        out[m] = per
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--split", default="discovery")
    s = sub.add_parser("run")
    s.add_argument("--model-analysis-id", required=True)
    s.add_argument("--split", default="discovery")
    s.add_argument("--max-rows", type=int, default=20)
    s.add_argument("--sources", nargs="+", default=["O", "D"])
    an = sub.add_parser("analyze")
    an.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "audit":
        res = {m: len(failures(m, args.split))
               for m in ("qwen25_7b_instruct", "llama32_3b_instruct",
                         "mistral7b_instruct_v03", "phi35_mini_instruct")}
        print(json.dumps({"split": args.split, "failure_rows": res}, indent=2))
    elif args.cmd == "run":
        print(json.dumps(run(args.model_analysis_id, args.split, args.max_rows, args.sources), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
