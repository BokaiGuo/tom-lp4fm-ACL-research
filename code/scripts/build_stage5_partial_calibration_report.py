#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _as_int(row: dict[str, str], key: str) -> int:
    return int(float(row.get(key, "0") or 0))


def _as_float(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "0") or 0.0)


def _decision_row(name: str, passed: bool, evidence: str, interpretation: str) -> dict[str, Any]:
    return {
        "gate": name,
        "status": "pass" if passed else "fail",
        "evidence": evidence,
        "interpretation": interpretation,
    }


def build_report(output_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    decision = _read_json(output_dir / "stage5_random_ensemble_decision.json")
    alpha_rows = _read_csv(output_dir / "stage5_random_ensemble_alpha_summary.csv")
    cell_rows = _read_csv(output_dir / "stage5_random_ensemble_cell_summary.csv")
    alphas = ", ".join(row["alpha"] for row in alpha_rows)
    n_alpha = len(alpha_rows)
    n_cell = len(cell_rows)
    alpha_bidirectional = sum(_as_int(row, "bidirectional_sign_passed") for row in alpha_rows)
    alpha_random = sum(_as_int(row, "random_ensemble_passed") for row in alpha_rows)
    alpha_argmax = sum(_as_int(row, "argmax_passed") for row in alpha_rows)
    alpha_erasure = sum(_as_int(row, "erasure_passed") for row in alpha_rows)
    cell_random = sum(_as_int(row, "random_ensemble_passed") for row in cell_rows)
    cell_causal = sum(_as_int(row, "causal_candidate_passed") for row in cell_rows)
    l1_cell_random = sum(
        _as_int(row, "random_ensemble_passed")
        for row in cell_rows
        if row.get("info_level") == "L1"
    )
    non_l1_cell_random = sum(
        _as_int(row, "random_ensemble_passed")
        for row in cell_rows
        if row.get("info_level") != "L1"
    )
    gate_rows = [
        _decision_row(
            "alpha_bidirectional_sign",
            alpha_bidirectional == n_alpha,
            f"{alpha_bidirectional}/{n_alpha} alpha rows",
            "Belief-labeled source and target directions keep the expected signs.",
        ),
        _decision_row(
            "alpha_random_p95_margin",
            alpha_random == n_alpha,
            f"{alpha_random}/{n_alpha} alpha rows",
            "Alpha-level belief magnitude must exceed random-direction p95.",
        ),
        _decision_row(
            "cell_random_p95_margin",
            cell_random == n_cell,
            f"{cell_random}/{n_cell} cells; L1={l1_cell_random}, non_L1={non_l1_cell_random}",
            "Cell-level calibration prevents L1-only success from hiding L3 failures.",
        ),
        _decision_row(
            "argmax_answer_control",
            alpha_argmax > 0,
            f"{alpha_argmax}/{n_alpha} alpha rows",
            "Mechanism promotion requires answer-channel movement, not only margin movement.",
        ),
        _decision_row(
            "erasure_answer_control",
            alpha_erasure > 0,
            f"{alpha_erasure}/{n_alpha} alpha rows",
            "Mechanism promotion requires belief erasure to beat random erasure.",
        ),
        _decision_row(
            "cell_causal_candidate",
            cell_causal > 0,
            f"{cell_causal}/{n_cell} cells",
            "No completed cell currently satisfies all causal gates.",
        ),
    ]
    lines = [
        "# Stage-5 Partial Calibration Report",
        "",
        "This report summarizes the currently merged Stage-5 final-token random-direction "
        "calibration outputs. It is partial evidence only; it must not replace the "
        "full alpha sweep decision.",
        "",
        "## Verdict",
        "",
        f"- Decision: `{decision.get('decision', 'missing')}`",
        f"- Paper action: `{decision.get('paper_action', 'missing')}`",
        f"- Covered alphas: `{alphas}`",
        f"- Alpha rows: `{n_alpha}`",
        f"- Cell rows: `{n_cell}`",
        f"- Cell random-calibrated rows: `{cell_random}/{n_cell}`",
        f"- Cell causal candidates: `{cell_causal}/{n_cell}`",
        "",
        "## Gate Matrix",
        "",
        "| gate | status | evidence | interpretation |",
        "| --- | --- | --- | --- |",
    ]
    for row in gate_rows:
        lines.append(
            f"| {row['gate']} | {row['status']} | {row['evidence']} | {row['interpretation']} |"
        )
    lines.extend(
        [
            "",
            "## Alpha-Level Rows",
            "",
            "| alpha | belief_abs | random_p95 | argmax | erasure | random_gate | causal_gate |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in alpha_rows:
        lines.append(
            "| {alpha} | {belief:.6f} | {random:.6f} | {argmax:.6f} | {erasure:.6f} | {rgate} | {cgate} |".format(
                alpha=row["alpha"],
                belief=_as_float(row, "belief_mean_abs_steering"),
                random=_as_float(row, "random_abs_p95"),
                argmax=_as_float(row, "mean_argmax_change"),
                erasure=_as_float(row, "erase_belief_delta_binding"),
                rgate=row["random_ensemble_passed"],
                cgate=row["causal_candidate_passed"],
            )
        )
    lines.extend(
        [
            "",
            "## Current Interpretation",
            "",
            "The completed alphas support bidirectional typed margin steering, but they do "
            "not support selective causal answer control. The random-p95 margin gate "
            "is L1-local so far, and argmax/erasure gates remain failed. The safe "
            "paper role is mechanism-boundary evidence and calibration progress, not "
            "a positive mechanism claim.",
            "",
            "## Promotion Boundary",
            "",
            "Promotion still requires the full Stage-5 alpha sweep to return "
            "`final_token_random_calibrated_causal_candidate` with cell-level random "
            "p95, argmax, and erasure support.",
            "",
        ]
    )
    return "\n".join(lines), gate_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Stage-5 partial calibration report.")
    parser.add_argument(
        "--output-dir",
        default=(
            "results/oral_readiness_pack_20260707/"
            "stage5_final_token_random_ensemble_alpha0p5_alpha1p0_partial"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    markdown, rows = build_report(output_dir)
    _write_text(output_dir / "stage5_partial_calibration_report.md", markdown)
    _write_csv(output_dir / "stage5_partial_calibration_gate_matrix.csv", rows)
    print(f"wrote Stage-5 partial calibration report to {output_dir}")


if __name__ == "__main__":
    main()
