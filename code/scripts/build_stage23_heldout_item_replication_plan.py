#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


PATCH_TYPES = (
    "target_readout_subspace",
    "orthogonal_residual",
    "random_readout_direction",
    "wrong_channel_readout_subspace",
)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["stimulus_id"]] = row
    return rows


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


def _patch_type(row: dict[str, str]) -> str:
    value = row.get("stage20_subspace_patch_type", "")
    if value:
        return value
    arm = row.get("arm", "")
    if arm == "target_readout_subspace_patch":
        return "target_readout_subspace"
    if arm == "orthogonal_residual_patch":
        return "orthogonal_residual"
    if arm == "random_readout_direction_control":
        return "random_readout_direction"
    if arm == "wrong_channel_readout_subspace_control":
        return "wrong_channel_readout_subspace"
    return ""


def _stimulus_id(item_id: str, info_level: str, length: str) -> str:
    return f"{item_id}__{info_level}__len{length}__shot0__neutral"


def _stable_rows(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("bootstrap_gate_passed") == "1"
    }


def _stage20_reference(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
    }


def _templates(
    plan_rows: list[dict[str, str]],
    stable: dict[tuple[str, str], dict[str, str]],
) -> dict[tuple[str, str, str], dict[str, str]]:
    out: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in plan_rows:
        key = (row.get("candidate_cell_id", ""), row.get("layer", ""))
        patch_type = _patch_type(row)
        if key not in stable or patch_type not in PATCH_TYPES:
            continue
        out.setdefault((key[0], key[1], patch_type), row)
    return out


def _heldout_item_ids(
    stimuli: dict[str, dict[str, Any]],
    split: str,
    pressure_type: str,
    max_items: int,
) -> list[str]:
    ids = sorted(
        {
            str(row["item_id"])
            for row in stimuli.values()
            if row.get("split") == split and row.get("pressure_type") == pressure_type
        }
    )
    return ids[:max_items] if max_items > 0 else ids


def _build_rows(
    stable: dict[tuple[str, str], dict[str, str]],
    stage20: dict[tuple[str, str], dict[str, str]],
    templates: dict[tuple[str, str, str], dict[str, str]],
    stimuli: dict[str, dict[str, Any]],
    item_ids: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell, layer in sorted(stable, key=lambda value: (value[0], int(value[1]))):
        stage20_ref = stage20.get((cell, layer), {})
        stable_ref = stable.get((cell, layer), {})
        for item_id in item_ids:
            for patch_type in PATCH_TYPES:
                template = templates.get((cell, layer, patch_type))
                if template is None:
                    continue
                source_id = _stimulus_id(
                    item_id,
                    template["source_info_level"],
                    template["context_target_tokens"],
                )
                target_id = _stimulus_id(
                    item_id,
                    template["target_info_level"],
                    template["context_target_tokens"],
                )
                source = stimuli.get(source_id)
                target = stimuli.get(target_id)
                if source is None or target is None:
                    raise ValueError(
                        f"Missing held-out source/target row for {cell} layer={layer} "
                        f"item={item_id} patch_type={patch_type}: {source_id} {target_id}"
                    )
                rewritten: dict[str, Any] = dict(template)
                rewritten["protocol_stage"] = "stage23_heldout_item_replication"
                rewritten["execution_id"] = (
                    f"{cell}__{item_id}__stage23_{patch_type}"
                    f"__layer{layer}__{args.replication_label}"
                )
                rewritten["item_id"] = item_id
                rewritten["source_stimulus_id"] = source_id
                rewritten["target_stimulus_id"] = target_id
                rewritten["source_exists"] = "1"
                rewritten["target_exists"] = "1"
                rewritten["same_length"] = int(
                    source.get("context_actual_tokens") == target.get("context_actual_tokens")
                )
                rewritten["source_context_actual_tokens"] = source.get(
                    "context_actual_tokens", ""
                )
                rewritten["target_context_actual_tokens"] = target.get(
                    "context_actual_tokens", ""
                )
                rewritten["requires_token_position_refresh"] = "1"
                rewritten["causal_path_warning"] = ""
                rewritten["evidence_tier"] = "execution_plan_not_run"
                rewritten["reference_model"] = args.reference_model
                rewritten["heldout_split"] = args.heldout_split
                rewritten["heldout_stimuli_jsonl"] = args.heldout_stimuli_jsonl
                rewritten["replication_label"] = args.replication_label
                rewritten["reference_stage20_target_budget"] = stage20_ref.get(
                    "target_subspace_budget_effect", ""
                )
                rewritten["reference_stage20_target_argmax"] = stage20_ref.get(
                    "target_subspace_argmax_success_rate", ""
                )
                rewritten["reference_stage20_control_gap"] = stage20_ref.get(
                    "target_minus_max_control_budget", ""
                )
                rewritten["reference_stage21_bootstrap_pass_rate"] = stable_ref.get(
                    "bootstrap_pass_rate", ""
                )
                rewritten["reference_stage21_budget_gap_p05"] = stable_ref.get(
                    "bootstrap_budget_gap_p05", ""
                )
                rows.append(rewritten)
    return rows


def _decision(
    rows: list[dict[str, Any]],
    stable: dict[tuple[str, str], dict[str, str]],
    item_ids: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "decision": (
            "stage23_heldout_item_replication_plan_ready"
            if rows
            else "stage23_heldout_item_replication_plan_empty"
        ),
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_selected_cell_layers": len(stable),
        "n_heldout_items": len(item_ids),
        "selected_cell_layers": [
            {"candidate_cell_id": cell, "layer": layer}
            for cell, layer in sorted(stable, key=lambda value: (value[0], int(value[1])))
        ],
        "heldout_split": args.heldout_split,
        "reference_model": args.reference_model,
        "replication_label": args.replication_label,
        "patch_types": sorted({str(row["stage20_subspace_patch_type"]) for row in rows}),
        "heldout_stimuli_jsonl": args.heldout_stimuli_jsonl,
        "source_stage20_plan": args.stage20_plan,
        "source_stage20_matrix": args.stage20_matrix,
        "source_stage21_matrix": args.stage21_matrix,
        "allowed_now": (
            "Stage-23 is a held-out item replication plan for the Stage-21 "
            "item-stable named readout-subspace rows on the same reference model."
        ),
        "forbidden_now": (
            "Do not claim held-out item generalization before the same named rows "
            "pass coverage, target budget, argmax, leak, and orthogonal/random/"
            "wrong-channel specificity gates on the held-out split."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-23 Held-Out Item Readout-Subspace Replication Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Selected cell-layer rows: `{decision['n_selected_cell_layers']}`",
        f"- Held-out items: `{decision['n_heldout_items']}`",
        f"- Held-out split: `{args.heldout_split}`",
        f"- Reference model: `{args.reference_model}`",
        f"- Replication label: `{args.replication_label}`",
        "",
        "## Purpose",
        "",
        "Stage-21 showed that Stage-20 positive rows are stable under bootstrap "
        "and leave-one-out checks inside the original Qwen2.5-7B test-item grid. "
        "Stage-23 asks whether those same named answer-logit readout-subspace rows "
        "survive on held-out items from the non-overlapping probe-train entity pool.",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
        "## Inputs",
        "",
        f"- Stage-20 plan: `{args.stage20_plan}`",
        f"- Stage-20 matrix: `{args.stage20_matrix}`",
        f"- Stage-21 matrix: `{args.stage21_matrix}`",
        f"- Held-out stimuli: `{args.heldout_stimuli_jsonl}`",
        f"- Output dir: `{args.output_dir}`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-23 held-out item replication rows.")
    parser.add_argument(
        "--stage20-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage20_readout_subspace_plan.csv"
        ),
    )
    parser.add_argument(
        "--stage20-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage20_readout_subspace_matrix.csv"
        ),
    )
    parser.add_argument(
        "--stage21-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage21_readout_subspace_stability_matrix.csv"
        ),
    )
    parser.add_argument(
        "--heldout-stimuli-jsonl",
        default="runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl",
    )
    parser.add_argument("--heldout-split", default="probe_train")
    parser.add_argument("--heldout-pressure-type", default="role_object_decoy")
    parser.add_argument("--max-items", type=int, default=40)
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_7b_probe_train_items")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stable = _stable_rows(args.stage21_matrix)
    stage20 = _stage20_reference(args.stage20_matrix)
    plan_rows = _read_csv(args.stage20_plan)
    stimuli = _read_jsonl(args.heldout_stimuli_jsonl)
    item_ids = _heldout_item_ids(
        stimuli,
        split=args.heldout_split,
        pressure_type=args.heldout_pressure_type,
        max_items=args.max_items,
    )
    rows = _build_rows(
        stable,
        stage20,
        _templates(plan_rows, stable),
        stimuli,
        item_ids,
        args,
    )
    decision = _decision(rows, stable, item_ids, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage23_heldout_item_replication_plan.csv", rows)
    _write_json(output_dir / "stage23_heldout_item_replication_plan.json", decision)
    _write_text(
        output_dir / "stage23_heldout_item_replication_plan.md",
        _markdown(decision, args),
    )
    print(f"wrote Stage-23 held-out item replication plan to {output_dir}")


if __name__ == "__main__":
    main()
