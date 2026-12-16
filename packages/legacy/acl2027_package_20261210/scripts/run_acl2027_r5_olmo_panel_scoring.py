#!/usr/bin/env python3
"""R5 OLMo 2 release-stage panel: fail-closed joint scoring of behavioral-mainline banks.

Implements the execution side of
``measurement_robustness_inference_only.R5_training_stage_panel`` in
``acl2027_workspace/behavioral_mainline_contract_20261122.json``. Inference only:
weights are loaded in non-quantized bfloat16, every parameter has
``requires_grad=False``, and scoring runs under ``torch.inference_mode``.

Scoring reuses ``score_candidate_batch`` from the primary runner, so the score
is the same ``joint_prompt_space_candidate_suffix_v2`` quantity: the sum of
candidate-plus-newline log probabilities after the raw prompt, no chat template,
no length normalization, microbatch 1, ties reported as ``TIE``.

Modes:

* ``--dry-run``: verify the checkpoint files against the download record, the
  tokenizer against the R5 audit, and list which rows would be scored. No
  model is loaded.
* ``--engineering-smoke``: score a small discovery-only slice; requires
  ``--acknowledge-exploratory-smoke``. Output is ``real_data_exploratory_smoke``
  and ``claim_eligible=false``.
* full scoring: requires ``--authorization`` pointing to an externally
  timestamped authorization whose hashes match the bank, the panel manifest,
  and the contract. Without it the runner refuses.

Rows that the R5 OLMo tokenizer audit marked ineligible are never scored.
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

from scripts.acl2027_gpu_exclusive import other_gpu_users, require_exclusive  # noqa: E402
from scripts.acl2027_resumable_scoring import ChunkedOutput, ResumeError, preflight_longest, run_chunked  # noqa: E402
from scripts.run_acl2027_fresh_joint_scoring_activations import (  # noqa: E402
    score_candidate_batch,
    validate_loaded_model,
)

BUILD_ID = "acl2027_r5_olmo_panel_scoring_20261122"
AUTHORIZATION_SCHEMA = "acl2027_r5_olmo_panel_authorization_v1"
CONTRACT = "acl2027_workspace/behavioral_mainline_contract_20261122.json"
FREEZE_BUNDLE = "acl2027_workspace/r5_olmo_panel_freeze_bundle_20261122.json"
SMOKE_ROWS_DEFAULT = 32
SMOKE_EVIDENCE_CLASS = "real_data_exploratory_smoke"
AUTHORIZED_EVIDENCE_CLASS = "real_fixed_checkpoint_forward_pass"


class RefusedError(RuntimeError):
    """Raised when a requested run is not permitted."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def checkpoint_entry(manifest: Mapping[str, Any], checkpoint_id: str) -> dict[str, Any]:
    for c in manifest["checkpoints"]:
        if c["checkpoint_id"] == checkpoint_id:
            return dict(c)
    raise RefusedError(f"checkpoint {checkpoint_id!r} is not in the R5 panel manifest")


def verify_weights(panel_dir: Path, entry: Mapping[str, Any], full_hash: bool) -> dict[str, Any]:
    """Check every downloaded file against the download record (size always; sha256 if ``full_hash``)."""
    dest = panel_dir / "weights" / entry["checkpoint_id"]
    record_path = dest / "download_record.json"
    if not record_path.is_file():
        raise RefusedError(f"{entry['checkpoint_id']}: download incomplete (no download_record.json)")
    record = json.loads(record_path.read_text())
    if record["commit"] != entry["commit"] or record["repo_id"] != entry["repo_id"]:
        raise RefusedError(f"{entry['checkpoint_id']}: download record identity differs from panel manifest")
    for name, meta in record["files"].items():
        path = dest / name
        if not path.is_file() or path.stat().st_size != meta["bytes"]:
            raise RefusedError(f"{entry['checkpoint_id']}/{name}: missing or wrong size")
        if full_hash and sha256(path) != meta["sha256"]:
            raise RefusedError(f"{entry['checkpoint_id']}/{name}: sha256 mismatch")
        if name == "tokenizer.json" and meta["sha256"] != entry["files"]["tokenizer.json"]:
            raise RefusedError(f"{entry['checkpoint_id']}: tokenizer.json differs from the audited tokenizer")
    return {"path": str(dest), "file_count": len(record["files"]), "total_bytes": record["total_bytes"],
            "record_sha256": sha256(record_path), "full_hash_verified": full_hash}


def eligible_rows(bank_path: Path, audit: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bank_sha = sha256(bank_path)
    entry = next((b for b in audit["banks"] if b["bank"]["sha256"] == bank_sha), None)
    if entry is None:
        raise RefusedError(f"bank {bank_path} (sha256 {bank_sha[:12]}) has no R5 OLMo tokenizer audit")
    excluded = set(entry["r5_ineligible_row_ids"])
    rows = [r for r in read_jsonl(bank_path) if r["row_id"] not in excluded]
    return rows, {"label": entry["label"], "sha256": bank_sha, "excluded_by_audit": len(excluded)}


def check_authorization(path: Path | None, bank_sha: str, manifest_sha: str, contract_sha: str,
                        checkpoint_id: str, freeze_sha: str | None = None,
                        splits: Sequence[str] = ("discovery", "validation")) -> list[str]:
    if path is None:
        return ["authorization_file_missing"]
    a = json.loads(path.read_text())
    reasons = []
    expected = {"schema_version": AUTHORIZATION_SCHEMA, "status": "externally_timestamped_execution_authorized",
                "scoring_authorized": True, "fixture": False}
    reasons += [f"{k}_mismatch" for k, v in expected.items() if a.get(k) != v]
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
    if a.get("panel_manifest_sha256") != manifest_sha:
        reasons.append("panel_manifest_sha256_mismatch")
    if a.get("contract_sha256") != contract_sha:
        reasons.append("contract_sha256_mismatch")
    if checkpoint_id not in a.get("checkpoints", []):
        reasons.append("checkpoint_not_authorized")
    if not set(splits) <= set(a.get("splits", [])):
        reasons.append("split_not_authorized")
    return reasons


def smoke_slice(rows: Sequence[Mapping[str, Any]], n: int) -> list[Mapping[str, Any]]:
    """Discovery-only slice, round-robin over (cell or bank type, representation) strata."""
    disc = [r for r in rows if r["split"] == "discovery"]
    if not disc:
        raise RefusedError("engineering smoke needs discovery rows")
    strata: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in sorted(disc, key=lambda r: r["row_id"]):
        strata.setdefault((str(r.get("cell") or r.get("bank_type")), str(r.get("representation"))), []).append(r)
    queues = [strata[k] for k in sorted(strata)]
    picked: list[Mapping[str, Any]] = []
    depth = 0
    while len(picked) < n and any(depth < len(q) for q in queues):
        for q in queues:
            if depth < len(q) and len(picked) < n:
                picked.append(q[(depth * 7919) % len(q)] if depth else q[0])
        depth += 1
    return picked


def winner(scores: Mapping[str, float], licensed: Sequence[str]) -> str:
    vals = {r: scores[r] for r in licensed}
    top = max(vals.values())
    best = [r for r, v in vals.items() if v == top]
    return best[0] if len(best) == 1 else "TIE"


def load_olmo(path: Path, gpu_memory_fraction: float, cpu_memory_gib: int, offload: Path) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is prohibited")
    free, _ = torch.cuda.mem_get_info()
    offload.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if tok.pad_token_id is None:
        raise RuntimeError("OLMo tokenizer has no pad token; left padding is undefined")
    has_bin = any(path.glob("*.bin"))
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.bfloat16, device_map="auto",
        max_memory={0: int(free * gpu_memory_fraction), "cpu": int(cpu_memory_gib * 1024**3)},
        offload_folder=str(offload), local_files_only=True, low_cpu_mem_usage=True,
        # SFT and DPO ship pickle .bin shards; load them tensor-only, never full unpickling.
        use_safetensors=not has_bin, weights_only=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel-dir", type=Path, default=Path("runs/acl2027_r5_olmo2_panel_draft_20261122"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--engineering-smoke", action="store_true")
    parser.add_argument("--acknowledge-exploratory-smoke", action="store_true")
    parser.add_argument("--smoke-rows", type=int, default=SMOKE_ROWS_DEFAULT)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--tokenizer-audit", type=Path, help="OLMo tokenizer audit (default: <panel-dir>/olmo_tokenizer_audit.json)")
    parser.add_argument("--full-hash", action="store_true", help="sha256 every weight file before loading")
    parser.add_argument("--splits", nargs="+", choices=("discovery", "validation", "locked_test"),
                        default=["discovery", "validation"])
    parser.add_argument("--open-locked-test", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--resume", action="store_true", help="continue a run in --output-dir with the same identity")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.97,
                        help="0.97 keeps all 32 OLMo 2 7B layers on a 16 GiB GPU (13.8 GiB peak in smoke)")
    parser.add_argument("--cpu-memory-gib", type=int, default=24)
    args = parser.parse_args()

    resolve = lambda p: p if p.is_absolute() else REPO / p  # noqa: E731
    panel_dir, bank, out = resolve(args.panel_dir), resolve(args.bank), resolve(args.output_dir)
    manifest_path = panel_dir / "panel_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = checkpoint_entry(manifest, args.checkpoint)
    audit_path = resolve(args.tokenizer_audit) if args.tokenizer_audit else panel_dir / "olmo_tokenizer_audit.json"
    audit = json.loads(audit_path.read_text())
    rows, bank_info = eligible_rows(bank, audit)
    weights = verify_weights(panel_dir, entry, args.full_hash or not (args.dry_run or args.engineering_smoke))
    hashes = {"bank": bank_info["sha256"], "panel_manifest": sha256(manifest_path),
              "contract": sha256(REPO / CONTRACT), "tokenizer_audit": sha256(audit_path)}

    if args.dry_run:
        print(json.dumps({"mode": "dry_run", "checkpoint": entry["checkpoint_id"], "commit": entry["commit"],
                          "weights": weights, "bank": bank_info, "eligible_rows": len(rows), "hashes": hashes},
                         indent=2))
        return 0
    if args.engineering_smoke:
        if not args.acknowledge_exploratory_smoke:
            raise RefusedError("--engineering-smoke requires --acknowledge-exploratory-smoke")
        targets, evidence = smoke_slice(rows, args.smoke_rows), SMOKE_EVIDENCE_CLASS
    else:
        freeze = REPO / FREEZE_BUNDLE
        freeze_sha = sha256(freeze) if freeze.is_file() else None
        if freeze_sha:
            bundle = json.loads(freeze.read_text())
            if bundle.get("hashes", {}).get("bank_sha256", {}).get(bank_info["label"]) != hashes["bank"]:
                raise RefusedError("bank differs from the frozen R5 bundle")
        if "locked_test" in args.splits and not args.open_locked_test:
            raise RefusedError("locked_test scoring requires --open-locked-test (protocol: once, after freeze)")
        reasons = check_authorization(args.authorization, hashes["bank"], hashes["panel_manifest"],
                                      hashes["contract"], entry["checkpoint_id"], freeze_sha, args.splits)
        if reasons:
            raise RefusedError("full scoring refused: " + ", ".join(reasons))
        targets, evidence = [r for r in rows if r["split"] in args.splits], AUTHORIZED_EVIDENCE_CLASS

    out.mkdir(parents=True, exist_ok=True)
    output = ChunkedOutput(out, {"bank_sha256": hashes["bank"], "checkpoint": entry["checkpoint_id"],
                                 "commit": entry["commit"], "evidence_class": evidence},
                           [r["row_id"] for r in targets], args.chunk_size, args.resume)

    import torch

    # Authorized runs refuse a shared GPU; smoke runs only record who else was on it.
    gpu_others = (require_exclusive(RefusedError) if evidence == AUTHORIZED_EVIDENCE_CLASS
                  else other_gpu_users())
    model, tok = load_olmo(Path(weights["path"]), args.gpu_memory_fraction, args.cpu_memory_gib,
                           out / "offload")
    load_report = validate_loaded_model(model)
    device_map = {str(k): str(v) for k, v in (getattr(model, "hf_device_map", {}) or {}).items()}
    load_report["non_gpu_modules"] = sorted(k for k, v in device_map.items() if v not in {"0", "cuda", "cuda:0"})
    torch.cuda.reset_peak_memory_stats()
    started, resumed_from = time.time(), output.completed_rows

    def score_row(r: Mapping[str, Any]) -> dict[str, Any]:
        scores, ids, token_scores, prompt_counts = score_candidate_batch(model, tok, [{**r, "cell_id": r["row_id"]}])
        licensed = r.get("licensed_roles") or list(r["candidate_answers"])
        return {"row_id": r["row_id"], "split": r["split"], "prompt_sha256": r["prompt_sha256"],
                "scores": scores[0], "token_scores": token_scores[0],
                "candidate_token_ids": ids[0], "prompt_token_count": prompt_counts[0],
                "licensed_roles": licensed, "winner_role": winner(scores[0], licensed)}

    with torch.inference_mode():
        preflight = preflight_longest([r for r in targets if r["row_id"] in set(output.remaining())], tok, score_row)
        scored = run_chunked(output, targets, score_row)
    report = {
        "build_id": BUILD_ID, "evidence_class": evidence, "claim_eligible": evidence == AUTHORIZED_EVIDENCE_CLASS,
        "checkpoint": entry, "weights": weights, "bank": bank_info, "hashes": hashes,
        "scoring_contract": "joint_prompt_space_candidate_suffix_v2; raw_causal; microbatch 1; no chat template",
        "rows_scored": len(scored), "rows_resumed_from_previous_runs": resumed_from,
        "seconds_this_run": round(time.time() - started, 1), "load_report": load_report,
        "gpu_memory_fraction": args.gpu_memory_fraction, "preflight_longest_row": preflight,
        "other_gpu_users_at_load": gpu_others,
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "cells_scored": dict(sorted(Counter(str(r.get("cell") or r.get("bank_type")) for r in targets).items())),
        "scores_sha256": sha256(out / "scores.jsonl"),
        "winner_counts": {k: sum(1 for s in scored if s["winner_role"] == k)
                          for k in sorted({s["winner_role"] for s in scored})},
    }
    (out / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("evidence_class", "claim_eligible", "rows_scored",
                                             "rows_resumed_from_previous_runs", "seconds_this_run",
                                             "winner_counts")}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RefusedError, ResumeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        raise SystemExit(2)
