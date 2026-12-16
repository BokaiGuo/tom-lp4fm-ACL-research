#!/usr/bin/env python3
"""Fail-closed joint scoring of the behavioral-mainline banks on the primary four-model panel.

Inference only. Scores Experiment A, B, and C bank rows (the A and B banks
include the compact-symbolic held-out family) for one frozen checkpoint from
``results/coling2027/candidate_set_program_20261008/frozen_model_panel.json``.

Scoring reuses ``score_candidate_batch`` from the primary runner, so the score
is exactly the contract's ``joint_prompt_space_candidate_suffix_v2`` quantity:
raw prompt, no chat template, candidate plus newline, summed log probability,
no length normalization, microbatch 1, ties reported as ``TIE``. Before
loading weights the runner checks:

* every file in the panel's ``local_files_sha256`` map (sizes always; sha256
  with ``--full-hash`` and always for authorized runs);
* that each scored row's prompt tokenization under the checkpoint's tokenizer
  matches the bank's recorded ``prompt_token_count`` and equal candidate
  lengths, so a bank built against a different tokenizer is refused.

Modes: ``--dry-run``; ``--engineering-smoke`` (discovery only, needs
``--acknowledge-exploratory-smoke``, never claim-eligible); full scoring needs
``--authorization`` with an external timestamp naming the freeze bundle hash.
``--splits`` limits full scoring; ``locked_test`` additionally needs
``--open-locked-test``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_acl2027_fresh_joint_scoring_activations import (  # noqa: E402
    joint_terminated_candidate_ids,
    score_candidate_batch,
    validate_loaded_model,
)
from scripts.acl2027_gpu_exclusive import other_gpu_users, require_exclusive  # noqa: E402
from scripts.acl2027_resumable_scoring import ChunkedOutput, ResumeError, preflight_longest, run_chunked  # noqa: E402
from scripts.run_acl2027_r5_olmo_panel_scoring import (  # noqa: E402
    RefusedError,
    sha256,
    smoke_slice,
    winner,
)

BUILD_ID = "acl2027_behavioral_mainline_scoring_20261124"
AUTHORIZATION_SCHEMA = "acl2027_behavioral_mainline_authorization_v1"
PANEL = "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"
CONTRACT = "acl2027_workspace/behavioral_mainline_contract_20261122.json"
FREEZE_BUNDLE = "acl2027_workspace/r5_olmo_panel_freeze_bundle_20261122.json"
SPLITS = ("discovery", "validation", "locked_test")
# Measured 2026-11-24 on a 16 GiB GPU with each bank's longest discovery prompt. Qwen2.5-7B runs out of memory
# at 0.97 (its 152k-vocabulary logits); at 0.88 the last 3 layers and lm_head are offloaded, peak 12.93 GiB,
# and scores on the smoke rows are identical to the full-GPU run.
DEFAULT_GPU_MEMORY_FRACTION = {"qwen25_7b_instruct": 0.88}
SMOKE_EVIDENCE_CLASS = "real_data_exploratory_smoke"
AUTHORIZED_EVIDENCE_CLASS = "real_fixed_checkpoint_forward_pass"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def panel_entry(analysis_id: str) -> dict[str, Any]:
    panel = json.loads((REPO / PANEL).read_text())
    for m in panel["models"]:
        if m["analysis_id"] == analysis_id:
            if m.get("precision") != "bfloat16" or m.get("quantization_allowed") is not False:
                raise RefusedError(f"{analysis_id}: panel entry is not non-quantized bfloat16")
            if m.get("runtime_ready") is not True or m.get("revision_resolved") is not True:
                raise RefusedError(f"{analysis_id}: panel entry is not runtime/revision ready")
            return m
    raise RefusedError(f"{analysis_id!r} is not in the frozen primary panel")


def verify_files(entry: Mapping[str, Any], full_hash: bool) -> dict[str, Any]:
    root = REPO / entry["local_path"]
    expected = entry["local_fingerprint"]["local_files_sha256"]
    shards = {s["name"]: s["bytes"] for s in entry["local_fingerprint"].get("weight_shards", [])}
    for name, digest in expected.items():
        path = root / name
        if not path.is_file():
            raise RefusedError(f"{entry['analysis_id']}/{name}: missing")
        if name in shards and path.stat().st_size != shards[name]:
            raise RefusedError(f"{entry['analysis_id']}/{name}: size differs from panel")
        if full_hash and sha256(path) != digest:
            raise RefusedError(f"{entry['analysis_id']}/{name}: sha256 differs from panel")
    return {"path": str(root), "files_checked": len(expected), "full_hash_verified": full_hash}


def check_tokenization(tok: Any, rows: Sequence[Mapping[str, Any]], analysis_id: str) -> None:
    """Refuse rows whose recorded tokenization does not match this checkpoint's tokenizer."""
    for r in rows:
        rec = r["tokenization"][analysis_id]
        prompt_ids = tok.encode(r["prompt"], add_special_tokens=False)
        if len(prompt_ids) != rec["prompt_token_count"]:
            raise RefusedError(f"{r['row_id']}: prompt tokens {len(prompt_ids)} != recorded {rec['prompt_token_count']}")
        lens = {len(joint_terminated_candidate_ids(tok, r["prompt"], c)[1]) for c in r["candidate_answers"].values()}
        if len(lens) != 1:
            raise RefusedError(f"{r['row_id']}: candidate lengths differ under {analysis_id}")


def check_authorization(path: Path | None, bank_sha: str, contract_sha: str, freeze_sha: str | None,
                        analysis_id: str, splits: Sequence[str]) -> list[str]:
    if path is None:
        return ["authorization_file_missing"]
    a = json.loads(path.read_text())
    reasons = [f"{k}_mismatch" for k, v in {"schema_version": AUTHORIZATION_SCHEMA,
               "status": "externally_timestamped_execution_authorized", "scoring_authorized": True,
               "fixture": False}.items() if a.get(k) != v]
    ts = a.get("external_timestamp")
    if not isinstance(ts, dict):
        reasons.append("external_timestamp_missing")
    else:
        if not str(ts.get("uri", "")).startswith("https://"):
            reasons.append("external_timestamp_uri_not_https")
        if not ts.get("timestamp"):
            reasons.append("external_timestamp_time_missing")
        if ts.get("verified") is not True:
            reasons.append("external_timestamp_not_verified")
        if not freeze_sha or ts.get("artifact_sha256") != freeze_sha:
            reasons.append("external_timestamp_artifact_not_freeze_bundle")
    if bank_sha not in a.get("bank_sha256", []):
        reasons.append("bank_sha256_not_authorized")
    if a.get("contract_sha256") != contract_sha:
        reasons.append("contract_sha256_mismatch")
    if analysis_id not in a.get("checkpoints", []):
        reasons.append("checkpoint_not_authorized")
    if not set(splits) <= set(a.get("splits", [])):
        reasons.append("split_not_authorized")
    return reasons


def load_model(path: Path, gpu_memory_fraction: float, cpu_memory_gib: int, offload: Path) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is prohibited")
    free, _ = torch.cuda.mem_get_info()
    offload.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id  # microbatch 1: padding never applied, id only needs to exist
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.bfloat16, device_map="auto",
        max_memory={0: int(free * gpu_memory_fraction), "cpu": int(cpu_memory_gib * 1024**3)},
        offload_folder=str(offload), local_files_only=True, low_cpu_mem_usage=True,
        trust_remote_code=True, use_safetensors=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-analysis-id", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--engineering-smoke", action="store_true")
    parser.add_argument("--acknowledge-exploratory-smoke", action="store_true")
    parser.add_argument("--smoke-rows", type=int, default=48)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["discovery", "validation"])
    parser.add_argument("--open-locked-test", action="store_true")
    parser.add_argument("--full-hash", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--resume", action="store_true", help="continue a run in --output-dir with the same identity")
    parser.add_argument("--gpu-memory-fraction", type=float,
                        help="default 0.97, or the per-model value in DEFAULT_GPU_MEMORY_FRACTION")
    parser.add_argument("--cpu-memory-gib", type=int, default=24)
    args = parser.parse_args()

    resolve = lambda p: p if p.is_absolute() else REPO / p  # noqa: E731
    bank, out = resolve(args.bank), resolve(args.output_dir)
    entry = panel_entry(args.model_analysis_id)
    rows = read_jsonl(bank)
    hashes = {"bank": sha256(bank), "contract": sha256(REPO / CONTRACT), "panel": sha256(REPO / PANEL)}
    authorized = not (args.dry_run or args.engineering_smoke)
    files = verify_files(entry, args.full_hash or authorized)

    if args.dry_run:
        print(json.dumps({"mode": "dry_run", "model": entry["analysis_id"], "revision": entry["revision"],
                          "files": files, "rows": len(rows), "hashes": hashes}, indent=2))
        return 0
    if args.engineering_smoke:
        if not args.acknowledge_exploratory_smoke:
            raise RefusedError("--engineering-smoke requires --acknowledge-exploratory-smoke")
        targets, evidence = smoke_slice(rows, args.smoke_rows), SMOKE_EVIDENCE_CLASS
    else:
        if "locked_test" in args.splits and not args.open_locked_test:
            raise RefusedError("locked_test scoring requires --open-locked-test (protocol: once, after freeze)")
        freeze = REPO / FREEZE_BUNDLE
        reasons = check_authorization(args.authorization, hashes["bank"], hashes["contract"],
                                      sha256(freeze) if freeze.is_file() else None, entry["analysis_id"], args.splits)
        if reasons:
            raise RefusedError("full scoring refused: " + ", ".join(reasons))
        targets, evidence = [r for r in rows if r["split"] in args.splits], AUTHORIZED_EVIDENCE_CLASS

    out.mkdir(parents=True, exist_ok=True)
    output = ChunkedOutput(out, {"bank_sha256": hashes["bank"], "model": entry["analysis_id"],
                                 "revision": entry["revision"], "evidence_class": evidence},
                           [r["row_id"] for r in targets], args.chunk_size, args.resume)

    import torch

    fraction = args.gpu_memory_fraction or DEFAULT_GPU_MEMORY_FRACTION.get(entry["analysis_id"], 0.97)
    # Authorized runs refuse a shared GPU; smoke runs only record who else was on it.
    gpu_others = (require_exclusive(RefusedError) if evidence == AUTHORIZED_EVIDENCE_CLASS
                  else other_gpu_users())
    model, tok = load_model(Path(files["path"]), fraction, args.cpu_memory_gib, out / "offload")
    check_tokenization(tok, targets, entry["analysis_id"])
    load_report = validate_loaded_model(model)
    device_map = {str(k): str(v) for k, v in (getattr(model, "hf_device_map", {}) or {}).items()}
    load_report["non_gpu_modules"] = sorted(k for k, v in device_map.items() if v not in {"0", "cuda", "cuda:0"})
    torch.cuda.reset_peak_memory_stats()
    started, resumed_from = time.time(), output.completed_rows

    def score_row(r: Mapping[str, Any]) -> dict[str, Any]:
        scores, ids, token_scores, prompt_counts = score_candidate_batch(model, tok, [{**r, "cell_id": r["row_id"]}])
        licensed = r.get("licensed_roles") or list(r["candidate_answers"])
        return {"row_id": r["row_id"], "split": r["split"], "prompt_sha256": r["prompt_sha256"],
                "scores": scores[0], "token_scores": token_scores[0], "candidate_token_ids": ids[0],
                "prompt_token_count": prompt_counts[0], "licensed_roles": licensed,
                "winner_role": winner(scores[0], licensed)}

    with torch.inference_mode():
        preflight = preflight_longest([r for r in targets if r["row_id"] in set(output.remaining())], tok, score_row)
        scored = run_chunked(output, targets, score_row)
    report = {"build_id": BUILD_ID, "evidence_class": evidence, "claim_eligible": evidence == AUTHORIZED_EVIDENCE_CLASS,
              "model": {k: entry[k] for k in ("analysis_id", "model_id", "revision")}, "files": files,
              "hashes": hashes, "splits": sorted({r["split"] for r in targets}),
              "scoring_contract": "joint_prompt_space_candidate_suffix_v2; raw prompt; microbatch 1; no chat template",
              "rows_scored": len(scored), "rows_resumed_from_previous_runs": resumed_from,
              "seconds_this_run": round(time.time() - started, 1), "load_report": load_report,
              "gpu_memory_fraction": fraction, "preflight_longest_row": preflight,
        "other_gpu_users_at_load": gpu_others,
              "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
              "cells_scored": dict(sorted(Counter(str(r.get("cell") or r.get("bank_type")) for r in targets).items())),
              "scores_sha256": sha256(out / "scores.jsonl")}
    (out / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("evidence_class", "claim_eligible", "rows_scored",
                                             "rows_resumed_from_previous_runs", "seconds_this_run",
                                             "peak_gpu_memory_gib")}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RefusedError, ResumeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        raise SystemExit(2)
