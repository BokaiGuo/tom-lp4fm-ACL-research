#!/usr/bin/env python3
"""Assemble the final evidence/claim matrix for paper writing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)

    project = Path("results/oral_readiness_pack_20260707")
    sources = {
        "stage34": project / "stage34_checkpoint_basis_transport_20260729/combined_audit/stage34_checkpoint_basis_transport_decision.json",
        "stage37": project / "stage37_mathematical_transport_theory_20260730/stitching_causal_audit/stage37_stitching_causal_decision.json",
        "stage39": project / "stage37_mathematical_transport_theory_20260730/functional_metric_applied_audit_20260731/stage39_functional_metric_decision.json",
        "stage40": project / "stage37_mathematical_transport_theory_20260730/typed_response_operator_audit_20260731/stage40_typed_response_operator_decision.json",
        "stage42": project / "stage37_mathematical_transport_theory_20260730/predictive_isotropic_gain_audit_20260731/stage42_predictive_gain_decision.json",
        "stage54": project / "stage54_factor_substitution_20260807/audit/stage54_factor_substitution_decision.json",
        "stage55": project / "stage55_hierarchical_topology_audit_20260819/stage55_hierarchical_decision.json",
        "linguistic_validity": project / "linguistic_validity_annotation_20260804/audit/linguistic_validity_decision.json",
    }
    decisions = {name: load(path) for name, path in sources.items()}

    rows = [
        {
            "claim": "Typed answer-interface directions are identifiable under named controls.",
            "status": "supported",
            "evidence": "Stage-34 corrected wrong-channel re-audit and selective basis transport",
            "allowed_wording": "named typed answer-interface rows selectively mediate answer control",
            "forbidden_wording": "broad belief control or complete writer localization",
        },
        {
            "claim": "A checkpoint trajectory increment predicts typed response geometry.",
            "status": "supported_with_boundary",
            "evidence": "Stage-37, Stage-40, Stage-41, Stage-42",
            "allowed_wording": "held-out first-order typed-interface transport and gain decomposition",
            "forbidden_wording": "global hidden-state equivalence or universal checkpoint transport",
        },
        {
            "claim": "The transport is a global downstream causal mechanism.",
            "status": "not_supported",
            "evidence": "Stage-37 partial coordinate-gauge rescue; Stage-39 bidirectional functional gate failed",
            "allowed_wording": "mixed, row-localized causal rescue",
            "forbidden_wording": "global causal functional covector or unique neural circuit",
        },
        {
            "claim": "Subadditive composition is topology-sensitive.",
            "status": "supported_as_behavioral_candidate",
            "evidence": "Stage-53 typed-topology localization",
            "allowed_wording": "third-order nonadditivity is localized to joint typed conflict topology",
            "forbidden_wording": "unique composition operator or shared bottleneck",
        },
        {
            "claim": "Topology localization transfers across linguistic factorizations.",
            "status": "not_supported",
            "evidence": "Stage-54 pooled contrast retained but item-level matched specificity gate failed; Stage-55 joint correlation 0.008",
            "allowed_wording": "pooled effect survives while item-level alignment rewires",
            "forbidden_wording": "construction-general topology law",
        },
        {
            "claim": "The linguistic manipulations are human-validated.",
            "status": "pending_annotation",
            "evidence": "Two submitted sheets contain no completed ratings",
            "allowed_wording": "generator-defined linguistic contrasts with validity audit pending",
            "forbidden_wording": "validated linguistic manipulation or human psycholinguistic conclusion",
        },
    ]

    decision = {
        "decision": "stage56_final_claim_matrix_ready",
        "sources": {name: str(path) for name, path in sources.items()},
        "claims": rows,
        "paper_story": (
            "Language descriptions alter typed source arbitration. The answer interface admits "
            "a measurable, locally transportable geometry, but compound composition is only "
            "partly topology-localized and rewires across linguistic factorizations."
        ),
        "minimum_remaining_experiment": (
            "No additional linguistic factor is required. If one final GPU experiment is run, "
            "run a preregistered construction-specific activation transport on independent held-out "
            "items; otherwise write the mixed causal/non-transportability boundary."
        ),
        "do_not_claim": [
            "construction-general topology law",
            "unique composition operator",
            "shared accessibility bottleneck",
            "broad hidden-state belief control",
            "human psycholinguistic universality",
        ],
    }
    (root / "stage56_final_claim_matrix.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    with (root / "stage56_final_claim_matrix.md").open("w", encoding="utf-8") as handle:
        handle.write("# Final Claim Matrix\n\n")
        handle.write(decision["paper_story"] + "\n\n")
        handle.write("| Claim | Status | Evidence | Allowed wording |\n|---|---|---|---|\n")
        for row in rows:
            handle.write(
                f"| {row['claim']} | `{row['status']}` | {row['evidence']} | {row['allowed_wording']} |\n"
            )
        handle.write("\n## Remaining Boundary\n\n")
        handle.write(decision["minimum_remaining_experiment"] + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
