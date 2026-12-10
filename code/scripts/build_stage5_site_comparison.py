#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean_abs_steering(row: dict[str, Any]) -> float:
    return (abs(float(row["source_delta_binding_margin"])) + abs(float(row["target_delta_binding_margin"]))) / 2.0


def _gate_passed(row: dict[str, Any], gate_name: str) -> bool:
    for gate in row["gates"]:
        if gate["gate"] == gate_name:
            return bool(gate["passed"])
    return False


def _comparison_row(label: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "site": label,
        "decision": data["decision"],
        "readout_key": data["readout_key"],
        "layer": data["layer"],
        "n_hard": data["n_hard"],
        "probe_selectivity": data["probe_selectivity"],
        "source_delta_binding_margin": data["source_delta_binding_margin"],
        "target_delta_binding_margin": data["target_delta_binding_margin"],
        "mean_abs_steering": _mean_abs_steering(data),
        "random_steer_delta_binding_margin": data["random_steer_delta_binding_margin"],
        "mean_argmax_change": data["mean_argmax_change"],
        "steering_magnitude_passed": int(_gate_passed(data, "steering_magnitude")),
        "random_control_passed": int(_gate_passed(data, "random_steering_control")),
        "queried_lp_specificity_passed": int(
            _gate_passed(data, "queried_logprob_specificity_diagnostic")
        ),
        "argmax_effect_passed": int(_gate_passed(data, "argmax_effect")),
        "erasure_effect_passed": int(_gate_passed(data, "erasure_effect")),
    }


def _write_report(
    path: Path,
    decision: dict[str, Any],
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    query = rows[0]
    final = rows[1]
    lines = [
        "# Stage-5 Site Comparison Report",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Paper action: `{decision['paper_action']}`",
        f"- Query-binding decision: `{query['decision']}`",
        f"- Final-token decision: `{final['decision']}`",
        f"- Query source: `{args.query_binding_decision}`",
        f"- Final source: `{args.final_token_decision}`",
        "",
        "## Headline",
        "",
        (
            "Stage-5 now supports a sharper mechanism boundary: the queried belief "
            "is strongly readable at query-local binding states, but direct "
            "intervention there is weak. The late final-token answer state is much "
            "more steerable in the belief-labeled direction, yet it still fails "
            "argmax and erasure gates and only has a single random-direction "
            "control. This is an answer-state arbitration candidate, not a "
            "completed causal belief mechanism."
        ),
        "",
        "## Site Comparison",
        "",
        "| site | probe selectivity | source delta | target delta | mean abs steering | random delta | argmax change |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['site']} | {float(row['probe_selectivity']):.4f} | "
            f"{float(row['source_delta_binding_margin']):.4f} | "
            f"{float(row['target_delta_binding_margin']):.4f} | "
            f"{float(row['mean_abs_steering']):.4f} | "
            f"{float(row['random_steer_delta_binding_margin']):.4f} | "
            f"{float(row['mean_argmax_change']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Gate Interpretation",
            "",
            "| site | steering magnitude | random control | queried-lp diagnostic | argmax | erasure |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['site']} | {row['steering_magnitude_passed']} | "
            f"{row['random_control_passed']} | {row['queried_lp_specificity_passed']} | "
            f"{row['argmax_effect_passed']} | {row['erasure_effect_passed']} |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "Allowed wording:",
            "",
            "```text",
            (
                "Belief-labeled information is readable at query-local binding "
                "states, but typed interventions show that late answer states are "
                "far more steerable. Because final-token steering still fails "
                "argmax and erasure gates and has only a single random-direction "
                "control, the current mechanism claim is answer-state arbitration "
                "pending causal calibration."
            ),
            "```",
            "",
            "Forbidden wording:",
            "",
            "```text",
            "Task descriptions causally protect a portable belief representation.",
            "The query-binding probe direction is the causal controller of answers.",
            "Final-token steering proves selective belief control without a random-direction ensemble and alpha sweep.",
            "```",
            "",
            "Next gate:",
            "",
            (
                "Run final-token random-direction ensembles and alpha sweeps. A main "
                "causal claim requires label-aligned bidirectional effects that exceed "
                "the random-direction distribution at a non-saturating alpha."
            ),
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-5 query/final site comparison.")
    parser.add_argument("--query-binding-decision", required=True)
    parser.add_argument("--final-token-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query = _read_json(args.query_binding_decision)
    final = _read_json(args.final_token_decision)
    query_row = _comparison_row("query_binding", query)
    final_row = _comparison_row("final_token", final)
    rows = [query_row, final_row]
    ratio = final_row["mean_abs_steering"] / max(query_row["mean_abs_steering"], 1e-9)
    decision = {
        "decision": "answer_state_arbitration_candidate_pending_causal_calibration",
        "paper_action": "main_text_mechanism_boundary_not_causal_protection",
        "final_to_query_mean_abs_steering_ratio": ratio,
        "query_binding_decision": query["decision"],
        "final_token_decision": final["decision"],
        "main_blocker": "final_token_argmax_erasure_and_random_ensemble_pending",
    }
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage5_site_comparison.csv", rows)
    _write_json(output_dir / "stage5_site_comparison_decision.json", decision)
    _write_report(output_dir / "stage5_site_comparison_report.md", decision, rows, args)
    print(f"wrote Stage-5 site comparison to {output_dir}")


if __name__ == "__main__":
    main()
