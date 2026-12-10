#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fields: list[str] = []
    seen = set()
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


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _seed_rows(rows: list[dict[str, str]], reference_layer: str) -> list[dict[str, str]]:
    wanted_arms = {"final_token_only_policy_patch", "same_margin_wrong_channel_direction"}
    by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    fallback: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        if row.get("arm") not in wanted_arms:
            continue
        key = (row["candidate_cell_id"], row["item_id"], row["arm"])
        fallback.setdefault(key, row)
        if row.get("layer") == reference_layer:
            by_key[key] = row
    for key, row in fallback.items():
        by_key.setdefault(key, row)
    return [by_key[key] for key in sorted(by_key)]


def _rewrite(row: dict[str, str], layer: str) -> dict[str, str]:
    rewritten = dict(row)
    arm = row["arm"]
    rewritten["protocol_stage"] = "stage19_readout_layer_sweep"
    rewritten["layer"] = layer
    rewritten["surfaces"] = "final_token"
    rewritten["control_role"] = (
        "stage19_readout_layer_sweep_candidate"
        if arm == "final_token_only_policy_patch"
        else "stage19_readout_layer_sweep_wrong_channel_control"
    )
    rewritten["execution_id"] = (
        f"{row['candidate_cell_id']}__{row['item_id']}__stage19_{arm}__layer{layer}"
    )
    rewritten["causal_path_warning"] = ""
    rewritten["requires_token_position_refresh"] = "0"
    rewritten["evidence_tier"] = "execution_plan_not_run"
    return rewritten


def _build_rows(source_rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    layers = _csv_values(args.layers)
    seeds = _seed_rows(source_rows, args.reference_layer)
    out: list[dict[str, str]] = []
    for row in seeds:
        for layer in layers:
            out.append(_rewrite(row, layer))
    return out


def _decision(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    cells = sorted({row["candidate_cell_id"] for row in rows})
    layers = sorted({row["layer"] for row in rows}, key=lambda value: int(value))
    arms = sorted({row["arm"] for row in rows})
    items = sorted({(row["candidate_cell_id"], row["item_id"]) for row in rows})
    return {
        "decision": "stage19_readout_layer_sweep_plan_ready" if rows else "stage19_readout_layer_sweep_plan_empty",
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_candidate_cells": len(cells),
        "n_cell_items": len(items),
        "candidate_cells": cells,
        "layers": layers,
        "arms": arms,
        "source_plan": args.stage16_plan,
        "reference_layer": args.reference_layer,
        "allowed_now": (
            "Stage-19 is the fallback mechanism object after Stage-17/18 negative writer "
            "localization: it tests whether the final-readout shortcut is a late-layer "
            "or residual-stream final-token readout path."
        ),
        "forbidden_now": (
            "Do not claim a selective readout path before the real sweep passes coverage, "
            "typed flip-budget, argmax, leak, and wrong-channel specificity gates."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-19 Readout Layer-Sweep Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Candidate cells: `{decision['n_candidate_cells']}`",
        f"- Cell-items: `{decision['n_cell_items']}`",
        f"- Layers: `{', '.join(decision['layers'])}`",
        f"- Arms: `{', '.join(decision['arms'])}`",
        "",
        "## Purpose",
        "",
        "Stage-16 localized the positive signal to final-token readout, Stage-17 ruled "
        "out single final-token self-attention/MLP branches under matched component "
        "controls, and Stage-18 ruled out the tested branch/layer bundles under "
        "matched bundle controls. Stage-19 changes the mechanism object again: the "
        "candidate is now a layerwise final-token residual/readout path, especially "
        "late layers close to the unembedding boundary.",
        "",
        "## Arms",
        "",
        "- `final_token_only_policy_patch`: candidate readout-path patch at each layer.",
        "- `same_margin_wrong_channel_direction`: same-layer wrong-channel final-token control.",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
        "## Inputs",
        "",
        f"- Stage-16 seed plan: `{args.stage16_plan}`",
        f"- Reference layer for unique seed rows: `{args.reference_layer}`",
        f"- Output dir: `{args.output_dir}`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-19 final-token readout layer-sweep rows.")
    parser.add_argument(
        "--stage16-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage16_readout_shortcut_plan.csv"
        ),
    )
    parser.add_argument("--layers", default="-16,-12,-10,-8,-6,-4,-2,-1")
    parser.add_argument("--reference-layer", default="-8")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    rows = _build_rows(_read_csv(args.stage16_plan), args)
    decision = _decision(rows, args)
    _write_csv(output_dir / "stage19_readout_layer_sweep_plan.csv", rows)
    _write_json(output_dir / "stage19_readout_layer_sweep_plan.json", decision)
    _write_text(output_dir / "stage19_readout_layer_sweep_plan.md", _markdown(decision, args))
    print(f"wrote Stage-19 readout layer-sweep plan to {output_dir}")


if __name__ == "__main__":
    main()
