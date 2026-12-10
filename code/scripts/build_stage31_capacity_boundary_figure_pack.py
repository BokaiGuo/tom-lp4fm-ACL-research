#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707")
PROTO_DIR = BASE_DIR / "stage14_flip_budget_intervention_protocol"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _parse_result(result: str) -> tuple[int, int]:
    first = result.split(" ", 1)[0]
    if "/" not in first:
        return 0, 0
    passed, total = first.split("/", 1)
    try:
        return int(passed), int(total)
    except ValueError:
        return 0, 0


def _figure_rows(stage30_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    scale_order = {"1.5B": 1, "3B": 2, "7B": 3}
    gate_order = {
        "fixed_layer_second_scale_readout_subspace": 1,
        "split_half_functional_answer_simplex_layer_sweep": 2,
        "eligible_only_functional_rescue": 3,
        "split_half_functional_answer_simplex_scale_threshold": 2,
        "eligible_only_intermediate_scale_rescue": 3,
        "same_model_heldout_item_readout_subspace": 4,
        "typed_answer_simplex_subspace": 5,
    }
    rows: list[dict[str, Any]] = []
    for row in stage30_rows:
        passed, total = _parse_result(row.get("result", ""))
        status = "positive" if total and passed == total else "negative"
        rows.append(
            {
                "scale_order": scale_order.get(row.get("scale", ""), 99),
                "gate_order": gate_order.get(row.get("gate", ""), 99),
                "scale": row.get("scale", ""),
                "model": row.get("model", ""),
                "stage": row.get("stage", ""),
                "gate": row.get("gate", ""),
                "paper_role": row.get("paper_role", ""),
                "status": status,
                "passed": passed,
                "total": total,
                "pass_rate": round(passed / total, 4) if total else "",
                "cell_label": f"{row.get('scale', '')} {row.get('stage', '')}: {passed}/{total}",
                "attack_closed": row.get("reviewer_attack_closed", ""),
                "boundary": row.get("boundary", ""),
            }
        )
    return sorted(rows, key=lambda item: (item["scale_order"], item["gate_order"], item["stage"]))


def _decide(stage30_decision: dict[str, Any], figure_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if (
        stage30_decision.get("decision") == "stage30_capacity_threshold_oral_pack_ready"
        and figure_rows
    ):
        decision = "stage31_capacity_boundary_figure_pack_ready"
        readiness = "paper_figure_data_ready"
        paper_action = "use_as_capacity_threshold_boundary_figure_source"
    else:
        decision = "stage31_capacity_boundary_figure_pack_incomplete"
        readiness = "missing_stage30_ready_input"
        paper_action = "repair_stage30_before_drawing_boundary_figure"
    return {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "n_figure_cells": len(figure_rows),
        "positive_cells": sum(1 for row in figure_rows if row["status"] == "positive"),
        "negative_cells": sum(1 for row in figure_rows if row["status"] == "negative"),
        "source_stage30_decision": stage30_decision.get("decision", "missing"),
        "allowed_claim": (
            "The figure may show a controlled boundary map: 7B named positives and "
            "tested 1.5B/3B negatives under increasingly repaired gates."
        ),
        "forbidden_claim": (
            "The figure must not imply broad transfer, internal-causal control, or "
            "universal absence in all smaller models."
        ),
    }


def _markdown(decision: dict[str, Any], figure_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-31 Capacity Boundary Figure Pack",
        "",
        "## Direct Verdict",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Paper action: `{decision['paper_action']}`",
        f"- Figure cells: `{decision['n_figure_cells']}`",
        "",
        "## Figure Encoding",
        "",
        "Use model scale as columns and gate strength as rows. Positive cells mark "
        "named Qwen2.5-7B answer-interface rows; negative cells mark tested 1.5B "
        "or 3B transfer/rescue failures. Each cell must link back to the audited "
        "stage decision and matrix row.",
        "",
        "## Figure Cells",
        "",
        "| scale | stage | gate | status | pass | attack closed | boundary |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in figure_rows:
        lines.append(
            "| {scale} | `{stage}` | {gate} | `{status}` | {passed}/{total} | {attack_closed} | {boundary} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Caption Stub",
            "",
            "Capacity-thresholded answer-interface geometry under counterfactual policy pressure. "
            "Named Qwen2.5-7B rows pass held-out and typed answer-simplex gates, while "
            "the same source rows fail fixed, functional, and eligible-only transfer "
            "or rescue gates on tested Qwen2.5-1.5B and Qwen2.5-3B scales. This is a "
            "controlled mechanism-boundary map, not broad model-family transfer or an "
            "internal-causal controller claim.",
            "",
            "## Claim Boundary",
            "",
            f"- Allowed: {decision['allowed_claim']}",
            f"- Forbidden: {decision['forbidden_claim']}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    stage30_decision = _read_json(PROTO_DIR / "stage30_capacity_threshold_oral_pack_decision.json")
    stage30_rows = _read_csv(PROTO_DIR / "stage30_capacity_threshold_oral_pack_matrix.csv")
    figure_rows = _figure_rows(stage30_rows)
    decision = _decide(stage30_decision, figure_rows)
    _write_csv(PROTO_DIR / "stage31_capacity_boundary_figure_cells.csv", figure_rows)
    _write_json(PROTO_DIR / "stage31_capacity_boundary_figure_decision.json", decision)
    _write_text(
        PROTO_DIR / "stage31_capacity_boundary_figure_pack.md",
        _markdown(decision, figure_rows),
    )
    print(f"wrote Stage-31 capacity boundary figure pack to {PROTO_DIR}")


if __name__ == "__main__":
    main()
