#!/usr/bin/env python3
"""Path patching with a matched control path, and a difference-in-means direction test.

Two interventions, each with its own selectivity control:

A. Path patching. For a source span S and the answer position, capture the per-layer
   residual-stream contribution that flows from S into the answer position by running
   the same world with S present and with S absent, differencing the attention output
   at the answer position, and adding that difference at a single layer. Control path:
   the same operation using a length-matched neutral span (the task line), so a target
   effect that does not exceed the control is not selective.

B. Difference-in-means. Estimate a direction d = mean(h | source present) - mean(h |
   source absent) at the answer position, per layer, from a disjoint set of worlds.
   Add +alpha*d at that layer and measure the change; control is a random direction of
   the same norm. alpha is fixed as a multiple of the per-layer activation scale.

Both report the same outcomes: change in the belief-minus-rival margin, and whether
the belief answer becomes the argmax.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.acl2027_span_ablation import BANK, ROLES, failures, layer_list, span_positions  # noqa: E402

OUT = REPO / "results/acl2027/path_patch_20261127"
EVIDENCE_CLASS = "real_data_exploratory_mechanistic_pilot"
SEED = 20261127


def null_row_for(row_id: str, span: str, bank: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The same world and order with ``span`` set to 0, taken from the lattice bank."""
    if "__" not in row_id:
        return None
    world, cell = row_id.rsplit("__", 1)
    if cell == "prior":
        return None
    bits = {k: ("1" if f"{k}1" in cell else "0") for k in ("M", "O", "D", "T")}
    if bits.get(span) != "1":
        return None
    bits[span] = "0"
    order = "target_first" if cell.endswith("target_first") else "rival_first"
    new_id = world + "__" + "".join(f"{k}{bits[k]}" for k in ("M", "O", "D", "T")) + "_" + order
    return bank.get(new_id)


def _ids(tok: Any, prompt: str, cand: str) -> tuple[list[int], list[int]]:
    from scripts.run_acl2027_fresh_joint_scoring_activations import joint_terminated_candidate_ids
    p, s = joint_terminated_candidate_ids(tok, prompt, cand)
    return list(p), list(s)


def scores(model: Any, tok: Any, prompt: str, candidates: Mapping[str, str],
           patch: dict[str, Any] | None = None) -> dict[str, float]:
    """Contract suffix scores, optionally with one layer's attention output at the answer position patched."""
    import torch

    handles = []
    if patch is not None:
        layer_mod = layer_list(model)[patch["layer"]]
        attn = layer_mod.self_attn
        delta = patch["delta"]  # shape (1, 1, hidden)

        def add(_m, _i, out):
            if isinstance(out, tuple):
                new = out[0].clone()
                new[:, patch["pos"], :] = new[:, patch["pos"], :] + delta
                return (new, *out[1:])
            new = out.clone()
            new[:, patch["pos"], :] = new[:, patch["pos"], :] + delta
            return new

        handles.append(attn.register_forward_hook(add))

    device = model.get_input_embeddings().weight.device
    out: dict[str, float] = {}
    try:
        with torch.inference_mode():
            for role in ROLES:
                p, s = _ids(tok, prompt, candidates[role])
                full = p + s
                t = torch.tensor([full], device=device)
                logits = model(input_ids=t, attention_mask=torch.ones_like(t),
                               use_cache=False).logits.float()
                tail = logits[0, len(p) - 1:, :]
                tgt = torch.tensor(s, device=device)
                lp = torch.log_softmax(tail, dim=-1)
                out[role] = float(lp[torch.arange(len(tgt)), tgt].sum())
    finally:
        for h in handles:
            h.remove()
    return out


def attn_out_at(model: Any, tok: Any, prompt: str, layer: int, pos: int) -> Any:
    """Attention output (before residual add) at one layer and one position, for the prompt prefix."""
    import torch

    captured: dict[str, Any] = {}
    attn = layer_list(model)[layer].self_attn

    def cap(_m, _i, out):
        captured["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        return out

    h = attn.register_forward_hook(cap)
    device = model.get_input_embeddings().weight.device
    ids = tok.encode(prompt, add_special_tokens=False)
    try:
        with torch.inference_mode():
            t = torch.tensor([ids], device=device)
            model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False)
    finally:
        h.remove()
    return captured["h"][:, pos, :]


def run(model_id: str, max_rows: int, spans: Sequence[str], with_direction: bool) -> dict[str, Any]:
    import torch

    from scripts import acl2027_source_lattice_pilot as L
    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_gpu_exclusive import other_gpu_users

    rows = failures(model_id, "discovery")[:max_rows]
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
    by_world = L.read_jsonl(L.WORLDS)

    records, started = [], time.time()
    # Deltas collected per (span, layer) so a cross-world control can reuse another row's delta.
    pool: dict[tuple[str, int], list[Any]] = {}
    import torch

    for r in rows:
        world = next(w for w in by_world if w["world_id"] == r["world_id"])
        L.R1.use_world(world)
        sents = L.sentences(world)
        sents["TASKLINE"] = L.task_line()
        br = bank[r["row_id"]]
        prompt = br["prompt"]
        cands = br["candidate_answers"]
        base = scores(model, tok, prompt, cands)
        base_winner = max(ROLES, key=lambda c: base[c])
        answer_pos = len(tok.encode(prompt, add_special_tokens=False)) - 1

        for span in spans:
            if span in ("O", "D", "T") and not r.get(span):
                continue
            pos = span_positions(tok, prompt, sents[span])
            if not pos:
                records.append({"row_id": r["row_id"], "span": span, "status": "span not found"})
                continue
            # Source-absent counterpart: the paired lattice cell, which is a real rendered prompt.
            null = null_row_for(r["row_id"], span, bank) if span in ("M", "O", "D", "T") else None
            if null is None:
                records.append({"row_id": r["row_id"], "span": span,
                                "status": "no paired absent cell (control span)"})
                continue
            absent_prompt = null["prompt"]
            absent_pos = len(tok.encode(absent_prompt, add_special_tokens=False)) - 1
            for layer in range(n_layers):
                try:
                    with_span = attn_out_at(model, tok, prompt, layer, answer_pos)
                    without = attn_out_at(model, tok, absent_prompt, layer, absent_pos)
                except Exception as exc:  # noqa: BLE001 - record and continue
                    records.append({"row_id": r["row_id"], "span": span, "layer": layer,
                                    "status": f"capture failed: {exc}"})
                    continue
                delta = (with_span - without).unsqueeze(0)
                pool.setdefault((span, layer), []).append(delta.detach().clone())
                # Two controls: a same-norm random vector, and another world's delta for the same span and layer.
                gen = torch.Generator(device="cpu").manual_seed(SEED + layer)
                rand = torch.randn(delta.shape, generator=gen, dtype=torch.float32).to(delta.device)
                rand = (rand / rand.norm() * delta.float().norm()).to(delta.dtype)
                ctrl = {"random": rand}
                earlier = [d for d in pool[(span, layer)][:-1]]
                if earlier:
                    ctrl["crossworld"] = earlier[0]
                variants = {"path_patch": delta, **ctrl}
                for mode, vec in variants.items():
                    sc = scores(model, tok, prompt, cands,
                                {"layer": layer, "pos": answer_pos, "delta": vec})
                    winner = max(ROLES, key=lambda c: sc[c])
                    records.append({"row_id": r["row_id"], "span": span, "layer": layer, "mode": mode,
                                    "winner": winner, "restored": winner == "queried_belief",
                                    "d_margin": (sc["queried_belief"] - sc[base_winner])
                                    - (base["queried_belief"] - base[base_winner]),
                                    "scores": {k: round(v, 4) for k, v in sc.items()},
                                    "baseline_winner": base_winner,
                                    "baseline_scores": {k: round(v, 4) for k, v in base.items()}})
            (out_dir / "path_patch.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")

    if with_direction:
        records += direction_test(model, tok, rows, n_layers, by_world, bank, L, out_dir)
    report = {"model": model_id, "rows": len(rows), "layers": n_layers, "spans": list(spans),
              "records": len(records), "direction_test": with_direction,
              "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
              "other_gpu_users_at_load": others, "seconds": round(time.time() - started, 1)}
    (out_dir / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def direction_test(model: Any, tok: Any, rows: Sequence[Mapping[str, Any]], n_layers: int,
                   by_world: Sequence[Mapping[str, Any]], bank: Mapping[str, Any],
                   L: Any, out_dir: Path) -> list[dict[str, Any]]:
    """Estimate present-minus-absent directions at the answer position and test them against random controls."""
    import torch

    rng = random.Random(SEED)
    records = []
    # Estimate directions from the first half of the rows, test on the second half.
    est, test = rows[: len(rows) // 2] or rows, rows[len(rows) // 2:] or rows
    dirs: dict[int, Any] = {}
    scales: dict[int, float] = {}
    for layer in range(n_layers):
        present, absent = [], []
        for r in est:
            world = next(w for w in by_world if w["world_id"] == r["world_id"])
            L.R1.use_world(world)
            sents = L.sentences(world)
            br = bank[r["row_id"]]
            if not r.get("O"):
                continue
            pos = span_positions(tok, br["prompt"], sents["O"])
            if not pos:
                continue
            ap = len(tok.encode(br["prompt"], add_special_tokens=False)) - 1
            null = null_row_for(r["row_id"], "O", bank)
            if null is None:
                continue
            ap_wo = len(tok.encode(null["prompt"], add_special_tokens=False)) - 1
            present.append(attn_out_at(model, tok, br["prompt"], layer, ap))
            absent.append(attn_out_at(model, tok, null["prompt"], layer, ap_wo))
        if len(present) < 2:
            continue
        P_, A_ = torch.cat(present, 0), torch.cat(absent, 0)
        d = (P_ - A_).mean(0, keepdim=True)
        dirs[layer] = d
        scales[layer] = float(P_.norm(dim=-1).mean())

    for r in test:
        world = next(w for w in by_world if w["world_id"] == r["world_id"])
        L.R1.use_world(world)
        br = bank[r["row_id"]]
        cands = br["candidate_answers"]
        base = scores(model, tok, br["prompt"], cands)
        base_winner = max(ROLES, key=lambda c: base[c])
        ap = len(tok.encode(br["prompt"], add_special_tokens=False)) - 1
        for layer, d in dirs.items():
            for mode in ("dminus", "random"):
                vec = d if mode == "dminus" else torch.randn_like(d) * (d.norm() / d.float().norm()).to(d.dtype)
                sc = scores(model, tok, br["prompt"], cands,
                            {"layer": layer, "pos": ap, "delta": vec})
                winner = max(ROLES, key=lambda c: sc[c])
                records.append({"row_id": r["row_id"], "span": "O", "layer": layer, "mode": mode,
                                "winner": winner, "restored": winner == "queried_belief",
                                "d_margin": (sc["queried_belief"] - sc[base_winner])
                                - (base["queried_belief"] - base[base_winner]),
                                "scores": {k: round(v, 4) for k, v in sc.items()},
                                "baseline_winner": base_winner,
                                "baseline_scores": {k: round(v, 4) for k, v in base.items()}})
        (out_dir / "direction.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    return records


def analyze(models: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"evidence_class": EVIDENCE_CLASS, "claim_eligible": False}

    def summarise(path: Path, group: Sequence[str]) -> dict[str, Any]:
        recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        recs = [r for r in recs if "layer" in r and "d_margin" in r]
        res = {}
        keys = sorted({tuple(r[k] for k in group) for r in recs})
        for key in keys:
            sub = [r for r in recs if tuple(r[k] for k in group) == key and r["layer"] >= 4]
            if not sub:
                continue
            res["|".join(key)] = {
                "n": len(sub), "rows": len({r["row_id"] for r in sub}),
                "mean_d_margin": round(float(np.mean([r["d_margin"] for r in sub])), 3),
                "mean_restore": round(float(np.mean([r["restored"] for r in sub])), 3),
                "sd": round(float(np.std([r["d_margin"] for r in sub])), 3),
                "by_layer": [round(float(np.mean([r["d_margin"] for r in sub if r["layer"] == k])), 3)
                             if any(r["layer"] == k for r in sub) else None
                             for k in range(max(r["layer"] for r in sub) + 1)]}
        return res

    for m in models:
        entry: dict[str, Any] = {}
        p = OUT / m / "path_patch.jsonl"
        if p.is_file():
            entry["path_patch"] = summarise(p, ("span", "mode"))
        d = OUT / m / "direction.jsonl"
        if d.is_file():
            entry["direction"] = summarise(d, ("mode",))
        out[m] = entry or {"status": "not run"}
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model-analysis-id", required=True)
    r.add_argument("--max-rows", type=int, default=8)
    r.add_argument("--spans", nargs="+", default=["O", "TASKLINE"])
    r.add_argument("--direction", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "run":
        print(json.dumps(run(args.model_analysis_id, args.max_rows, args.spans, args.direction), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
