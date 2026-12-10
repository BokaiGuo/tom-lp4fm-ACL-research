#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote corrected Stage-34 wrong-channel control audit.")
    parser.add_argument(
        "--decision",
        default=(
            "results/oral_readiness_pack_20260707/stage34_checkpoint_basis_transport_20260729/"
            "corrected_wrong_channel_reaudit/stage24_answer_simplex_subspace_decision.json"
        ),
    )
    parser.add_argument(
        "--matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage34_checkpoint_basis_transport_20260729/"
            "corrected_wrong_channel_reaudit/stage24_answer_simplex_subspace_matrix.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "results/oral_readiness_pack_20260707/stage34_checkpoint_basis_transport_20260729/"
            "corrected_control_promotion"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = json.loads(Path(args.decision).read_text(encoding="utf-8"))
    with Path(args.matrix).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    promoted = (
        decision.get("decision") == "stage24_answer_simplex_subspace_replicated_all_named_rows"
        and len(rows) == 3
        and all(row.get("answer_simplex_subspace_gate_passed") == "1" for row in rows)
    )
    digest: list[dict[str, Any]] = []
    for row in rows:
        digest.append(
            {
                "candidate_cell_id": row["candidate_cell_id"],
                "layer": row["layer"],
                "target_budget_effect": float(row["target_simplex_budget_effect"]),
                "wrong_channel_budget_effect": float(row["wrong_channel_budget_effect"]),
                "target_minus_max_control_budget": float(row["target_minus_max_control_budget"]),
                "target_argmax_success_rate": float(row["target_simplex_argmax_success_rate"]),
                "wrong_channel_argmax_success_rate": float(row["wrong_channel_argmax_success_rate"]),
                "gate_passed": int(row["answer_simplex_subspace_gate_passed"]),
            }
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "corrected_control_gate_digest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(digest[0]))
        writer.writeheader()
        writer.writerows(digest)
    promotion = {
        "decision": (
            "stage34_corrected_wrong_channel_control_promoted"
            if promoted
            else "stage34_corrected_wrong_channel_control_not_promoted"
        ),
        "n_named_rows": len(rows),
        "n_gate_passed_rows": sum(row["gate_passed"] for row in digest),
        "source_decision": decision.get("decision"),
        "allowed_now": (
            "Qwen2.5-7B-Instruct contains three named, held-out-replicated typed answer-simplex rows "
            "that beat orthogonal, random, and true wrong-channel basis controls."
            if promoted
            else "Report the corrected audit as a failed or partial control replication."
        ),
        "forbidden_now": (
            "Do not claim broad belief control, checkpoint transfer, or complete writer localization."
        ),
    }
    (output_dir / "corrected_control_promotion_decision.json").write_text(
        json.dumps(promotion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Corrected Wrong-Channel Control Promotion",
        "",
        f"- Decision: `{promotion['decision']}`",
        f"- Gate-passed rows: `{promotion['n_gate_passed_rows']}/{promotion['n_named_rows']}`",
        "",
        "| cell | layer | target budget | wrong budget | target-control gap | target argmax | wrong argmax | gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in digest:
        lines.append(
            "| {candidate_cell_id} | {layer} | {target_budget_effect:.4f} | "
            "{wrong_channel_budget_effect:.4f} | {target_minus_max_control_budget:.4f} | "
            "{target_argmax_success_rate:.3f} | {wrong_channel_argmax_success_rate:.3f} | "
            "{gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            promotion["allowed_now"],
            "",
            promotion["forbidden_now"],
            "",
        ]
    )
    (output_dir / "corrected_control_promotion_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(promotion, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
