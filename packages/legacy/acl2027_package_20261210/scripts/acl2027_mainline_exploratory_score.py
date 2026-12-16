#!/usr/bin/env python3
"""Exploratory scoring of the behavioral-mainline A/B banks (no authorization, no locked test).

Why this exists
---------------
``run_acl2027_behavioral_mainline_scoring.py`` refuses full scoring without an
externally timestamped authorization file naming the freeze bundle hash. That gate
protects *claim-eligible* results and must not be bypassed with a hand-written
authorization. This script is the exploratory counterpart used throughout this
project (cf. the source-lattice pilot): it uses the same panel entry, the same file
verification, the same ``score_candidate_batch`` and therefore the same
``joint_prompt_space_candidate_suffix_v2`` quantity, but

* scores only ``discovery`` and ``validation`` — any ``locked_test`` row is refused;
* writes ``evidence_class = real_data_exploratory_pilot`` and ``claim_eligible: false``;
* never records itself as an authorized or engineering-smoke run.

The output ``scores.jsonl`` has the same schema as the main runner's, so
``analyze_acl2027_behavioral_mainline_gates.py`` reads it unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.acl2027_gpu_exclusive import other_gpu_users  # noqa: E402
from scripts.acl2027_resumable_scoring import (  # noqa: E402
    ChunkedOutput,
    ResumeError,
    preflight_longest,
    run_chunked,
)
from scripts.run_acl2027_behavioral_mainline_scoring import (  # noqa: E402
    DEFAULT_GPU_MEMORY_FRACTION,
    check_tokenization,
    load_model,
    read_jsonl,
    verify_files,
)
from scripts.acl2027_exploratory_panel import panel_entry  # noqa: E402
from scripts.run_acl2027_fresh_joint_scoring_activations import score_candidate_batch  # noqa: E402
from scripts.run_acl2027_r5_olmo_panel_scoring import RefusedError, sha256, winner  # noqa: E402

EVIDENCE_CLASS = "real_data_exploratory_pilot"
ALLOWED_SPLITS = ("discovery", "validation")


def check_tokenization_lenient(tok, rows, analysis_id: str) -> int:
    """Contract check, relaxed for a checkpoint whose tokenizer is not in the bank.

    The frozen banks record per-tokenizer metadata so a bank built for a different
    tokenizer is refused. A checkpoint added after the freeze has no such entry; rebuilding
    the bank is not acceptable (the token-matched filler is chosen across all panel
    tokenizers, so its prompts change). For those rows we verify the invariant that must
    hold for any valid scoring run — all four candidate continuations are the same token
    length — and report how many rows were checked this way. Rows that *do* have an entry
    for this tokenizer are checked exactly as the frozen runner checks them.
    """
    from scripts.run_acl2027_fresh_joint_scoring_activations import joint_terminated_candidate_ids

    lenient = 0
    for r in rows:
        rec = r["tokenization"].get(analysis_id)
        if rec is None:
            lenient += 1
        else:
            ids = tok.encode(r["prompt"], add_special_tokens=False)
            if len(ids) != rec["prompt_token_count"]:
                raise RefusedError(f"{r['row_id']}: prompt tokens {len(ids)} != recorded {rec['prompt_token_count']}")
        lens = {len(joint_terminated_candidate_ids(tok, r["prompt"], c)[1]) for c in r["candidate_answers"].values()}
        if len(lens) != 1:
            raise RefusedError(f"{r['row_id']}: candidate lengths differ under {analysis_id}")
    return lenient


def score(model_id: str, bank: Path, out: Path, splits: tuple[str, ...],
          gpu_memory_fraction: float = 0.0, cpu_memory_gib: int = 24,
          chunk_size: int = 200, resume: bool = True) -> dict[str, Any]:
    import torch

    bad = sorted(set(splits) - set(ALLOWED_SPLITS))
    if bad:
        raise RefusedError(f"exploratory scoring refuses splits {bad}; allowed {ALLOWED_SPLITS}")
    rows = read_jsonl(bank)
    locked = [r["row_id"] for r in rows if r["split"] not in ALLOWED_SPLITS]
    targets = [r for r in rows if r["split"] in splits]
    if not targets:
        raise RefusedError(f"no rows in splits {splits}")

    entry = panel_entry(model_id)
    files = verify_files(entry, full_hash=False)
    out.mkdir(parents=True, exist_ok=True)
    output = ChunkedOutput(out, {"bank_sha256": sha256(bank), "model": model_id,
                                 "revision": entry["revision"], "evidence_class": EVIDENCE_CLASS,
                                 "splits": sorted(splits)},
                           [r["row_id"] for r in targets], chunk_size, resume=resume)

    others = other_gpu_users()
    fraction = gpu_memory_fraction or {**DEFAULT_GPU_MEMORY_FRACTION, "qwen3_8b_instruct": 0.85}.get(model_id, 0.97)
    model, tok = load_model(Path(files["path"]), fraction, cpu_memory_gib, out / "offload")
    lenient_rows = check_tokenization_lenient(tok, targets, model_id)

    def score_row(r: Mapping[str, Any]) -> dict[str, Any]:
        scores, ids, token_scores, prompt_counts = score_candidate_batch(model, tok, [{**r, "cell_id": r["row_id"]}])
        licensed = r.get("licensed_roles") or list(r["candidate_answers"])
        return {"row_id": r["row_id"], "split": r["split"], "prompt_sha256": r["prompt_sha256"],
                "scores": scores[0], "token_scores": token_scores[0],
                "candidate_token_ids": ids[0], "prompt_token_count": prompt_counts[0],
                "licensed_roles": licensed, "winner_role": winner(scores[0], licensed)}

    started = time.time()
    with torch.inference_mode():
        preflight = preflight_longest([r for r in targets if r["row_id"] in set(output.remaining())], tok, score_row)
        scored = run_chunked(output, targets, score_row)
    report = {
        "evidence_class": EVIDENCE_CLASS, "claim_eligible": False,
        "mode": "exploratory_discovery_validation_only",
        "model": {k: entry[k] for k in ("analysis_id", "model_id", "revision")},
        "bank": str(bank.relative_to(REPO)) if bank.is_relative_to(REPO) else str(bank),
        "bank_sha256": sha256(bank), "splits": sorted(splits),
        "rows_scored_this_run": len(scored), "locked_test_rows_present_in_bank": len(locked),
        "locked_test_rows_scored": 0,
        "tokenization_rows_checked_leniently": lenient_rows,
        "scoring_contract": "joint_prompt_space_candidate_suffix_v2; raw prompt; microbatch 1; no chat template",
        "seconds": round(time.time() - started, 1), "other_gpu_users_at_load": others,
        "gpu_memory_fraction": fraction, "preflight_longest_row": preflight,
        "cells_scored": dict(sorted(Counter(str(r.get("cell") or r.get("bank_type")) for r in targets).items())),
        "scores_sha256": sha256(out / "scores.jsonl"),
    }
    (out / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-analysis-id", required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=ALLOWED_SPLITS, default=["discovery", "validation"])
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--gpu-memory-fraction", type=float, default=0.0)
    p.add_argument("--cpu-memory-gib", type=int, default=24)
    p.add_argument("--no-resume", action="store_true")
    a = p.parse_args()
    resolve = lambda x: x if x.is_absolute() else REPO / x  # noqa: E731
    print(json.dumps(score(a.model_analysis_id, resolve(a.bank), resolve(a.output_dir), tuple(a.splits),
                           a.gpu_memory_fraction, a.cpu_memory_gib, a.chunk_size, not a.no_resume), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RefusedError, ResumeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        raise SystemExit(2)
