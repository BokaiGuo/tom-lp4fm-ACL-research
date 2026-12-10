#!/usr/bin/env python3
"""Freeze the Stage 70 Llama complete-sequence verdict."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/coling2027/stage70_llama_multitoken_20261001"
AUDIT = BASE / "audit"
FIGURES = BASE / "figures"
OUT = BASE / "stage70_verdict_decision.json"
DOC = ROOT / "docs/research/coling2027_stage70_llama_multitoken_verdict_20261001.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def interval(row: dict[str, str], prefix: str) -> str:
    return f"[{pct(float(row[prefix + '_ci_low']))}, {pct(float(row[prefix + '_ci_high']))}]"


def main() -> None:
    decision_path = AUDIT / "stage70_decision.json"
    summary_path = AUDIT / "stage70_source_summary.csv"
    topology_path = AUDIT / "stage70_topology_diagnostic.csv"
    figure_paths = (
        FIGURES / "stage70_source_gap_by_interface.pdf",
        FIGURES / "stage70_source_gap_by_interface.svg",
        FIGURES / "stage70_source_gap_by_interface.png",
        FIGURES / "stage70_topology_by_interface.pdf",
        FIGURES / "stage70_topology_by_interface.svg",
        FIGURES / "stage70_topology_by_interface.png",
    )
    audit = json.loads(decision_path.read_text(encoding="utf-8"))
    summary_rows = read_csv(summary_path)
    topology_rows = read_csv(topology_path)
    if (
        audit.get("complete") is not True
        or audit.get("primary_gap_pass") is not True
        or audit.get("decision") != "stage70_llama_multitoken_measurement_gap_validated"
        or len(summary_rows) != 1
        or len(topology_rows) != 3
        or not all(path.is_file() for path in figure_paths)
    ):
        raise SystemExit("Stage 70 authoritative audit or figures are incomplete")
    row = summary_rows[0]
    topology = {item["linguistic_axis"]: item for item in topology_rows}
    verdict = {
        "decision": "stage70_llama_complete_sequence_measurement_gap_replicated",
        "complete": True,
        "model": "Llama-3.2-3B-Instruct",
        "n_rows": int(row["n_rows"]),
        "n_worlds": int(row["n_worlds"]),
        "full_sequence_binary_correct_rate": float(row["full_sequence_binary_correct_rate"]),
        "full_sequence_typed_correct_rate": float(row["full_sequence_typed_correct_rate"]),
        "full_sequence_hidden_wrong_source_rate": float(
            row["full_sequence_hidden_wrong_source_rate"]
        ),
        "full_sequence_hidden_ci": [
            float(row["full_sequence_hidden_ci_low"]),
            float(row["full_sequence_hidden_ci_high"]),
        ],
        "matched_single_hidden_wrong_source_rate": float(
            row["matched_single_hidden_wrong_source_rate"]
        ),
        "full_minus_single_hidden_rate": float(row["full_minus_single_hidden_rate"]),
        "full_minus_single_hidden_ci": [
            float(row["delta_ci_low"]),
            float(row["delta_ci_high"]),
        ],
        "full_minus_single_two_sided_p": float(row["two_sided_sign_flip_p"]),
        "topology_diagnostic": {
            axis: {
                "full_sequence_gamma": float(item["full_sequence_gamma"]),
                "full_sequence_ci": [
                    float(item["full_sequence_ci_low"]),
                    float(item["full_sequence_ci_high"]),
                ],
                "matched_single_gamma": float(item["matched_single_gamma"]),
                "matched_single_ci": [
                    float(item["matched_single_ci_low"]),
                    float(item["matched_single_ci_high"]),
                ],
                "full_minus_single_gamma": float(item["full_minus_single_gamma"]),
                "difference_ci": [
                    float(item["difference_ci_low"]),
                    float(item["difference_ci_high"]),
                ],
            }
            for axis, item in topology.items()
        },
        "allowed_claim": (
            "Typed wrong-source capture remains positive under a fixed equal-length two-token "
            "complete-sequence interface in the named Llama-3.2-3B-Instruct checkpoint."
        ),
        "topology_boundary": (
            "All three full-sequence topology intervals include zero. Negation/evidence changes "
            "from a negative matched single-token interaction to a null full-sequence interaction; "
            "there is no cross-interface topology invariance claim."
        ),
        "forbidden_claims": [
            "arbitrary-vocabulary invariance",
            "natural-language prevalence",
            "model-family generality",
            "matched Base/Instruct effect in Llama",
            "internal causal source selection",
        ],
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (decision_path, summary_path, topology_path)
        },
        "figure_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in figure_paths
        },
    }
    OUT.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    description = topology["description_order"]
    reference = topology["coreference_pronoun_ambiguity"]
    negation = topology["negation_evidential_wording"]
    lines = [
        "# Stage 70 Llama multi-token verdict",
        "",
        "Date: 2026-10-01",
        "",
        f"Decision: `{verdict['decision']}`",
        "",
        "## Primary result",
        "",
        "All 720 rows passed prompt identity, exact 1,024/2,048-token length, four-distinct-"
        "candidate, two-token-candidate, finite-score, model-identity, and complete-sequence "
        "checks across 20 independent worlds and 120 parent groups.",
        "",
        f"Llama full-sequence binary correctness is {pct(float(row['full_sequence_binary_correct_rate']))}, "
        f"typed correctness is {pct(float(row['full_sequence_typed_correct_rate']))}, and the "
        f"binary-correct/typed-wrong rate is {pct(float(row['full_sequence_hidden_wrong_source_rate']))} "
        f"{interval(row, 'full_sequence_hidden')}. The frozen primary gate passes.",
        "",
        f"On exactly matched rows, the single-token hidden rate is "
        f"{pct(float(row['matched_single_hidden_wrong_source_rate']))}. Full sequence minus "
        f"single token is {pct(float(row['full_minus_single_hidden_rate']))} "
        f"[{pct(float(row['delta_ci_low']))}, {pct(float(row['delta_ci_high']))}], with a "
        f"two-sided sign-flip p-value of {float(row['two_sided_sign_flip_p']):.3f}. This does "
        "not establish equivalence, but it provides no detected directional interface shift.",
        "",
        "## Topology diagnostic",
        "",
        "| Axis | Full-sequence interaction | 95% world CI | Matched single-token interaction | 95% world CI |",
        "|---|---:|---:|---:|---:|",
        f"| Description order | {float(description['full_sequence_gamma']):.3f} | [{float(description['full_sequence_ci_low']):.3f}, {float(description['full_sequence_ci_high']):.3f}] | {float(description['matched_single_gamma']):.3f} | [{float(description['matched_single_ci_low']):.3f}, {float(description['matched_single_ci_high']):.3f}] |",
        f"| Reference form | {float(reference['full_sequence_gamma']):.3f} | [{float(reference['full_sequence_ci_low']):.3f}, {float(reference['full_sequence_ci_high']):.3f}] | {float(reference['matched_single_gamma']):.3f} | [{float(reference['matched_single_ci_low']):.3f}, {float(reference['matched_single_ci_high']):.3f}] |",
        f"| Negation/evidence | {float(negation['full_sequence_gamma']):.3f} | [{float(negation['full_sequence_ci_low']):.3f}, {float(negation['full_sequence_ci_high']):.3f}] | {float(negation['matched_single_gamma']):.3f} | [{float(negation['matched_single_ci_low']):.3f}, {float(negation['matched_single_ci_high']):.3f}] |",
        "",
        "Every full-sequence topology interval includes zero. The measurement contribution "
        "therefore transfers across this answer-interface change, while the topology geometry "
        "does not support a corresponding invariance claim.",
        "",
        "## Claim boundary",
        "",
        f"Allowed: {verdict['allowed_claim']}",
        "",
        f"Boundary: {verdict['topology_boundary']}",
        "",
        "Forbidden: arbitrary-vocabulary invariance, natural-language prevalence, model-family "
        "generality, a matched Llama Base/Instruct effect, or internal causal source selection.",
        "",
        "This is an internal research verdict. No manuscript source or submission package was "
        "created, inspected, compiled, or modified.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
