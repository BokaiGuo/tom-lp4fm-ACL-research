#!/usr/bin/env python3
"""Assemble paper-ready evidence after the matched Base/Instruct gate."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_matrix(path: str | Path) -> dict[str, dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return {row["predicate"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruct-dir", required=True)
    parser.add_argument("--qwen3-dir", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--claim-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    models = (
        ("Qwen2.5-7B-Instruct", Path(args.instruct_dir)),
        ("Qwen3-8B", Path(args.qwen3_dir)),
        ("Qwen2.5-7B Base", Path(args.base_dir)),
    )
    rows = []
    for model, directory in models:
        decision = load_json(directory / "stage52_independent_saturation_decision.json")
        matrix = load_matrix(directory / "stage52_independent_saturation_matrix.csv")
        for predicate in ("reportative", "factive"):
            record = matrix[predicate]
            rows.append({
                "model": model,
                "predicate": predicate,
                "mean_saturation_residual": float(record["mean_saturation_residual"]),
                "saturation_ci_low": float(record["saturation_ci_low"]),
                "saturation_ci_high": float(record["saturation_ci_high"]),
                "weakest_gain_ci_low": float(record["weakest_gain_ci_low"]),
                "average_gain_ci_low": float(record["average_gain_ci_low"]),
                "predicate_gate_pass": int(record["predicate_gate_pass"]),
                "full_model_gate_pass": int(all(bool(value) for value in decision["gates"].values())),
            })

    claim = load_json(args.claim_decision)
    if claim["decision"] == "qwen25_family_saturation_with_qwen3_generation_boundary":
        title = "When Descriptions Bind Beliefs: Source-Accessibility Saturation and Its Checkpoint Boundary"
    elif claim["decision"] == "instruct_checkpoint_specific_directional_saturation":
        title = "When Descriptions Bind Beliefs: Source-Accessibility Saturation in an Instruction-Tuned Language Model"
    else:
        title = "When Descriptions Bind Beliefs: Checkpoint-Sensitive Source-Accessibility Composition in Language Models"

    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    with (output / "matched_checkpoint_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    pack = {
        "decision": "matched_checkpoint_submission_pack_ready",
        "scientific_decision": claim["decision"],
        "recommended_title": title,
        "allowed_now": claim["allowed_now"],
        "forbidden_now": claim["forbidden_now"],
        "paper_update_required": True,
    }
    (output / "submission_decision.json").write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Matched checkpoint saturation result", "",
        f"**Recommended title:** {title}", "",
        f"**Scientific decision:** `{claim['decision']}`", "",
        claim["allowed_now"], "",
        "| Model | Predicate | Residual [95% CI] | Predicate gate | Full model gate |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['predicate']} | "
            f"{row['mean_saturation_residual']:.3f} "
            f"[{row['saturation_ci_low']:.3f}, {row['saturation_ci_high']:.3f}] | "
            f"{row['predicate_gate_pass']} | {row['full_model_gate_pass']} |"
        )
    (output / "paper_ready_result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(pack, indent=2))


if __name__ == "__main__":
    main()
