#!/usr/bin/env python3
"""R4 generation sentinel: greedy decoding of the fixed R4 sample (inference only).

Decodes the rows listed in ``runs/acl2027_r4_generation_sentinel_draft_20261122/sample.jsonl``
with the contract's readout: greedy, temperature 0, ``max_new_tokens`` 16, the
same raw prompt as scoring (no chat template). Writes ``generations.jsonl``
(``row_id``, ``text``) for ``analyze_acl2027_robustness_r1_r2_r4.py r4``.

Works for both panels: ``--model-analysis-id`` for the primary four-model
panel, or ``--olmo-checkpoint`` for the R5 OLMo panel. File checks and
authorization reuse the matching scoring runner, so a run is permitted exactly
when scoring of the same bank would be.

Locked-test rows (``decode_now=false`` in the sample) are never decoded unless
``--open-locked-test`` is given and the authorization lists ``locked_test``.
``--engineering-smoke`` decodes a few discovery rows and is never claim-eligible.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import run_acl2027_behavioral_mainline_scoring as P  # noqa: E402
from scripts import run_acl2027_r5_olmo_panel_scoring as O  # noqa: E402
from scripts.build_acl2027_r4_generation_sentinel import DECODING  # noqa: E402

SAMPLE = REPO / "runs/acl2027_r4_generation_sentinel_draft_20261122/sample.jsonl"


def greedy_decode(model: Any, tok: Any, prompt: str, max_new_tokens: int) -> str:
    """Greedy decoding with a full forward pass per step and no KV cache.

    Used for every model instead of ``generate()``: Phi-3.5's bundled modeling code is incompatible with the
    installed transformers cache API. Without a cache each step recomputes the whole prefix, which gives the
    plain argmax continuation; stops at the tokenizer's EOS.
    """
    import torch

    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device)
    start = ids.shape[1]
    eos = {t for t in ([tok.eos_token_id] if isinstance(tok.eos_token_id, int) else (tok.eos_token_id or []))}
    for _ in range(max_new_tokens):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, -1, :]
        nxt = int(torch.argmax(logits.float(), dim=-1).item())
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
        if nxt in eos:
            break
    return tok.decode(ids[0, start:], skip_special_tokens=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--model-analysis-id")
    who.add_argument("--olmo-checkpoint")
    parser.add_argument("--experiment-label", required=True, help="sample label, e.g. A, B, A_pseudoword")
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--engineering-smoke", action="store_true")
    parser.add_argument("--acknowledge-exploratory-smoke", action="store_true")
    parser.add_argument("--smoke-rows", type=int, default=8)
    parser.add_argument("--open-locked-test", action="store_true")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.97)
    parser.add_argument("--cpu-memory-gib", type=int, default=24)
    args = parser.parse_args()

    bank = args.bank if args.bank.is_absolute() else REPO / args.bank
    out = args.output_dir if args.output_dir.is_absolute() else REPO / args.output_dir
    rows = {r["row_id"]: r for r in P.read_jsonl(bank)}
    sample = [s for s in P.read_jsonl(SAMPLE) if s["experiment"] == args.experiment_label]
    if not sample:
        raise P.RefusedError(f"no R4 sample rows for experiment label {args.experiment_label!r}")
    missing = [s["row_id"] for s in sample if s["row_id"] not in rows]
    if missing:
        raise P.RefusedError(f"{len(missing)} sample rows are not in the bank (e.g. {missing[0]}); redraw the sample")

    if args.engineering_smoke:
        if not args.acknowledge_exploratory_smoke:
            raise P.RefusedError("--engineering-smoke requires --acknowledge-exploratory-smoke")
        targets = [rows[s["row_id"]] for s in sample if s["split"] == "discovery"][: args.smoke_rows]
        evidence = P.SMOKE_EVIDENCE_CLASS
    else:
        splits = ["discovery", "validation"] + (["locked_test"] if args.open_locked_test else [])
        bank_sha = P.sha256(bank)
        freeze = REPO / P.FREEZE_BUNDLE
        freeze_sha = P.sha256(freeze) if freeze.is_file() else None
        if args.model_analysis_id:
            reasons = P.check_authorization(args.authorization, bank_sha, P.sha256(REPO / P.CONTRACT), freeze_sha,
                                            args.model_analysis_id, splits)
        else:
            panel = REPO / "runs/acl2027_r5_olmo2_panel_draft_20261122/panel_manifest.json"
            reasons = O.check_authorization(args.authorization, bank_sha, P.sha256(panel),
                                            P.sha256(REPO / P.CONTRACT), args.olmo_checkpoint, freeze_sha)
            if args.open_locked_test:
                reasons.append("olmo_locked_test_decoding_not_supported_by_r5_authorization_schema")
        if reasons:
            raise P.RefusedError("generation refused: " + ", ".join(reasons))
        targets = [rows[s["row_id"]] for s in sample if s["decode_now"] or args.open_locked_test]
        evidence = P.AUTHORIZED_EVIDENCE_CLASS

    from scripts.acl2027_gpu_exclusive import other_gpu_users, require_exclusive
    gpu_others = (require_exclusive(P.RefusedError) if evidence == P.AUTHORIZED_EVIDENCE_CLASS else other_gpu_users())
    if args.model_analysis_id:
        entry = P.panel_entry(args.model_analysis_id)
        path = Path(P.verify_files(entry, full_hash=not args.engineering_smoke)["path"])
        model, tok = P.load_model(path, args.gpu_memory_fraction, args.cpu_memory_gib, out / "offload")
        model_id = {"analysis_id": entry["analysis_id"], "revision": entry["revision"]}
    else:
        manifest = json.loads((REPO / "runs/acl2027_r5_olmo2_panel_draft_20261122/panel_manifest.json").read_text())
        entry = O.checkpoint_entry(manifest, args.olmo_checkpoint)
        weights = O.verify_weights(REPO / "runs/acl2027_r5_olmo2_panel_draft_20261122", entry,
                                   full_hash=not args.engineering_smoke)
        model, tok = O.load_olmo(Path(weights["path"]), args.gpu_memory_fraction, args.cpu_memory_gib, out / "offload")
        model_id = {"checkpoint_id": entry["checkpoint_id"], "commit": entry["commit"]}

    import torch

    out.mkdir(parents=True, exist_ok=True)
    started, gens = time.time(), []
    with torch.inference_mode():
        for r in targets:
            text = greedy_decode(model, tok, r["prompt"], DECODING["max_new_tokens"])
            gens.append({"row_id": r["row_id"], "split": r["split"], "text": text})
    (out / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens), encoding="utf-8")
    manifest_out = {"evidence_class": evidence, "claim_eligible": evidence == P.AUTHORIZED_EVIDENCE_CLASS,
                    "model": model_id, "bank_sha256": P.sha256(bank), "sample_sha256": P.sha256(SAMPLE),
                    "experiment_label": args.experiment_label, "decoding": DECODING, "rows_decoded": len(gens),
                    "other_gpu_users_at_load": gpu_others,
                    "seconds": round(time.time() - started, 1),
                    "generations_sha256": P.sha256(out / "generations.jsonl")}
    (out / "run_manifest.json").write_text(json.dumps(manifest_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest_out[k] for k in ("evidence_class", "rows_decoded", "seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except P.RefusedError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        raise SystemExit(2)
