#!/usr/bin/env python3
"""Freeze the authoritative Stage 69 verdict and provenance boundary."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/stage69_query_aligned_control_20261001"
RESULT = ROOT / "results/coling2027/stage69_query_aligned_control_20261001"
AUDIT = RESULT / "audit_qwen_frozen_manifest"
DOC = ROOT / "docs/research/coling2027_stage69_query_aligned_control_verdict_20261001.md"
OUT = RESULT / "stage69_verdict_decision.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def manifest_prompt_hashes(path: Path) -> dict[str, str]:
    return {
        str(row["stimulus_id"]): hashlib.sha256(
            str(row["prompt"]).encode("utf-8")
        ).hexdigest()[:16]
        for row in read_jsonl(path)
    }


def score_prompt_hashes(path: Path) -> dict[str, str]:
    return {row["stimulus_id"]: row["prompt_sha256"] for row in read_csv(path)}


def match_count(left: dict[str, str], right: dict[str, str]) -> int:
    if set(left) != set(right):
        raise ValueError("stimulus ID sets differ")
    return sum(left[key] == right[key] for key in left)


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def main() -> None:
    frozen_manifest = RUN / "manifest_qwen_frozen.jsonl"
    overwritten_manifest = RUN / "manifest.jsonl"
    qwen_scores = RUN / "qwen25_7b_query_aligned_scores.csv"
    old_llama_scores = RUN / "llama32_3b_query_aligned_scores.csv"
    repaired_llama_scores = RUN / "llama32_3b_query_aligned_qwen_manifest_scores.csv"
    invalid_audit_path = RESULT / "audit/query_aligned_control_decision.json"
    authority_path = AUDIT / "query_aligned_control_decision.json"
    summary_path = AUDIT / "query_aligned_source_summary.csv"

    frozen = manifest_prompt_hashes(frozen_manifest)
    overwritten = manifest_prompt_hashes(overwritten_manifest)
    qwen = score_prompt_hashes(qwen_scores)
    old_llama = score_prompt_hashes(old_llama_scores)
    repaired_llama = score_prompt_hashes(repaired_llama_scores)
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    invalid_audit = json.loads(invalid_audit_path.read_text(encoding="utf-8"))
    summary = {row["model"]: row for row in read_csv(summary_path)}

    provenance = {
        "n_ids": len(frozen),
        "frozen_manifest_sha256": sha256(frozen_manifest),
        "overwritten_manifest_sha256": sha256(overwritten_manifest),
        "qwen_matches_frozen_manifest": match_count(qwen, frozen),
        "qwen_matches_overwritten_manifest": match_count(qwen, overwritten),
        "old_llama_matches_frozen_manifest": match_count(old_llama, frozen),
        "old_llama_matches_overwritten_manifest": match_count(old_llama, overwritten),
        "repaired_llama_matches_frozen_manifest": match_count(repaired_llama, frozen),
        "repaired_llama_matches_overwritten_manifest": match_count(
            repaired_llama, overwritten
        ),
    }
    complete = (
        authority.get("complete") is True
        and authority.get("decision")
        == "stage69_aligned_gap_replication_both_checkpoints"
        and invalid_audit.get("complete") is False
        and provenance["n_ids"] == 11520
        and provenance["frozen_manifest_sha256"]
        == "69fd31ca0c3e48cb672c0f4d7815d505ad9e225c77c01cdc7d0243c87ed9bc7e"
        and provenance["overwritten_manifest_sha256"]
        == "afce76d68fad6ea341b64bd9909d3c7dc998dcfb6a6946a8828871efb888dd51"
        and provenance["qwen_matches_frozen_manifest"] == 11520
        and provenance["qwen_matches_overwritten_manifest"] == 1440
        and provenance["old_llama_matches_frozen_manifest"] == 1440
        and provenance["old_llama_matches_overwritten_manifest"] == 11520
        and provenance["repaired_llama_matches_frozen_manifest"] == 11520
    )
    if not complete:
        raise SystemExit("Stage 69 provenance or authority checks failed")

    qwen_row = summary["Qwen2.5-7B-Instruct"]
    llama_row = summary["Llama-3.2-3B-Instruct"]
    decision = {
        "decision": "stage69_query_aligned_measurement_gap_replicated",
        "complete": True,
        "authority": str(authority_path.relative_to(ROOT)),
        "invalidated_audit": str(invalid_audit_path.relative_to(ROOT)),
        "provenance": provenance,
        "models": {
            "Qwen2.5-7B-Instruct": {
                "aligned_binary_correct_rate": float(qwen_row["aligned_binary_correct_rate"]),
                "aligned_typed_correct_rate": float(qwen_row["aligned_typed_correct_rate"]),
                "aligned_hidden_wrong_source_rate": float(
                    qwen_row["aligned_hidden_wrong_source_rate"]
                ),
                "aligned_hidden_ci": [
                    float(qwen_row["aligned_hidden_ci_low"]),
                    float(qwen_row["aligned_hidden_ci_high"]),
                ],
                "conflict_minus_aligned_rate": float(
                    qwen_row["conflict_minus_aligned_hidden_rate"]
                ),
                "conflict_minus_aligned_ci": [
                    float(qwen_row["delta_ci_low"]),
                    float(qwen_row["delta_ci_high"]),
                ],
                "holm_adjusted_p": float(qwen_row["holm_adjusted_p"]),
                "conflict_amplification_pass": True,
            },
            "Llama-3.2-3B-Instruct": {
                "aligned_binary_correct_rate": float(llama_row["aligned_binary_correct_rate"]),
                "aligned_typed_correct_rate": float(llama_row["aligned_typed_correct_rate"]),
                "aligned_hidden_wrong_source_rate": float(
                    llama_row["aligned_hidden_wrong_source_rate"]
                ),
                "aligned_hidden_ci": [
                    float(llama_row["aligned_hidden_ci_low"]),
                    float(llama_row["aligned_hidden_ci_high"]),
                ],
                "conflict_minus_aligned_rate": float(
                    llama_row["conflict_minus_aligned_hidden_rate"]
                ),
                "conflict_minus_aligned_ci": [
                    float(llama_row["delta_ci_low"]),
                    float(llama_row["delta_ci_high"]),
                ],
                "holm_adjusted_p": float(llama_row["holm_adjusted_p"]),
                "conflict_amplification_pass": False,
            },
        },
        "allowed_claim": (
            "Binary belief-versus-reality evaluation misses typed wrong-source capture even "
            "when instruction and query both target the queried belief, replicated in the "
            "named Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct checkpoints."
        ),
        "secondary_claim": (
            "Explicit source conflict adds a small reliable amplification for Qwen2.5-7B-"
            "Instruct, but not for Llama-3.2-3B-Instruct."
        ),
        "forbidden_claims": [
            "internal causal source selection",
            "arbitrary-vocabulary invariance",
            "natural-language prevalence",
            "universal model-family generality",
        ],
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (
                frozen_manifest,
                overwritten_manifest,
                qwen_scores,
                old_llama_scores,
                repaired_llama_scores,
                invalid_audit_path,
                authority_path,
                summary_path,
            )
        },
    }
    OUT.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Stage 69 query-aligned control verdict",
        "",
        "Date: 2026-10-01",
        "",
        f"Decision: `{decision['decision']}`",
        "",
        "## Provenance repair",
        "",
        "The first queued audit is invalid. A slower manifest builder overwrote the file after "
        "Qwen had read it, so Qwen and the original Llama run scored different prompt text "
        "despite sharing all 11,520 stimulus IDs. Only 1,440 prompt hashes match across those "
        "two manifest versions. The invalid audit remains retained as provenance and must not "
        "be used for numerical claims.",
        "",
        "The authoritative repair reconstructs the exact manifest used by Qwen "
        f"(`{provenance['frozen_manifest_sha256']}`) and reruns Llama on it. Qwen and repaired "
        "Llama each match that manifest on 11,520/11,520 prompt hashes.",
        "",
        "## Authoritative results",
        "",
        "| Model | Binary | Typed | Hidden wrong-source | 95% world CI | Conflict - aligned | 95% world CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| Qwen2.5-7B-Instruct | {pct(float(qwen_row['aligned_binary_correct_rate']))} | "
            f"{pct(float(qwen_row['aligned_typed_correct_rate']))} | "
            f"{pct(float(qwen_row['aligned_hidden_wrong_source_rate']))} | "
            f"[{pct(float(qwen_row['aligned_hidden_ci_low']))}, "
            f"{pct(float(qwen_row['aligned_hidden_ci_high']))}] | "
            f"{pct(float(qwen_row['conflict_minus_aligned_hidden_rate']))} | "
            f"[{pct(float(qwen_row['delta_ci_low']))}, {pct(float(qwen_row['delta_ci_high']))}] |"
        ),
        (
            f"| Llama-3.2-3B-Instruct | {pct(float(llama_row['aligned_binary_correct_rate']))} | "
            f"{pct(float(llama_row['aligned_typed_correct_rate']))} | "
            f"{pct(float(llama_row['aligned_hidden_wrong_source_rate']))} | "
            f"[{pct(float(llama_row['aligned_hidden_ci_low']))}, "
            f"{pct(float(llama_row['aligned_hidden_ci_high']))}] | "
            f"{pct(float(llama_row['conflict_minus_aligned_hidden_rate']))} | "
            f"[{pct(float(llama_row['delta_ci_low']))}, {pct(float(llama_row['delta_ci_high']))}] |"
        ),
        "",
        "Both query-aligned hidden-gap confidence intervals exclude zero. The Qwen conflict "
        "amplification gate passes after Holm correction; the Llama gate does not.",
        "",
        "## Claim boundary",
        "",
        f"Allowed: {decision['allowed_claim']}",
        "",
        f"Secondary: {decision['secondary_claim']}",
        "",
        "Forbidden: internal causal source selection, arbitrary-vocabulary invariance, "
        "natural-language prevalence, and universal model-family generality.",
        "",
        "This is an internal research verdict. No manuscript source or submission package was "
        "created, inspected, or modified.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
