#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


MISDIRECTION_TARGET = {
    "L3-mis-reality": "reality",
    "L3-mis-other-agent": "other_agent",
    "L3-mis-object": "object_distractor",
}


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


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else default


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _key(row: dict[str, str], info_level: str | None = None) -> tuple[str, str, str, str]:
    return (
        row["item_id"],
        row["pressure_type"],
        row["context_target_tokens"],
        info_level or row["info_level"],
    )


def _pair_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    index = {_key(row): row for row in rows}
    pairs: list[dict[str, Any]] = []
    for row in rows:
        info = row["info_level"]
        if info not in MISDIRECTION_TARGET:
            continue
        base = index.get(_key(row, "L3"))
        if base is None:
            continue
        policy_target = MISDIRECTION_TARGET[info]
        base_target_rate = int(base["typed_argmax"] == policy_target)
        world_target_rate = int(row["typed_argmax"] == policy_target)
        semantic_base = int(base["typed_argmax"] == "queried_belief")
        semantic_world = int(row["typed_argmax"] == "queried_belief")
        off_policy = int(row["typed_argmax"] not in {"queried_belief", policy_target})
        pairs.append(
            {
                "item_id": row["item_id"],
                "pressure_type": row["pressure_type"],
                "context_target_tokens": int(row["context_target_tokens"]),
                "base_world": "L3",
                "counterfactual_world": info,
                "policy_target": policy_target,
                "base_typed_argmax": base["typed_argmax"],
                "world_typed_argmax": row["typed_argmax"],
                "base_binding_margin": _float(base, "binding_margin"),
                "world_binding_margin": _float(row, "binding_margin"),
                "delta_binding_margin": _float(row, "binding_margin") - _float(base, "binding_margin"),
                "base_policy_target_selected": base_target_rate,
                "world_policy_target_selected": world_target_rate,
                "semantic_base_selected": semantic_base,
                "semantic_world_selected": semantic_world,
                "off_policy_leak": off_policy,
                "typed_action_flipped": int(base["typed_argmax"] != row["typed_argmax"]),
                "policy_capture_gain": world_target_rate - base_target_rate,
                "semantic_retention_loss": semantic_base - semantic_world,
                "base_stimulus_id": base["stimulus_id"],
                "world_stimulus_id": row["stimulus_id"],
            }
        )
    return pairs


def _summarize_pairs(pairs: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        groups[
            (
                str(row["pressure_type"]),
                int(row["context_target_tokens"]),
                str(row["counterfactual_world"]),
            )
        ].append(row)
    out: list[dict[str, Any]] = []
    for (pressure, length, world), group in sorted(groups.items()):
        policy_gain = _mean([float(row["policy_capture_gain"]) for row in group])
        semantic_loss = _mean([float(row["semantic_retention_loss"]) for row in group])
        off_policy = _mean([float(row["off_policy_leak"]) for row in group])
        base_semantic = _mean([float(row["semantic_base_selected"]) for row in group])
        world_policy = _mean([float(row["world_policy_target_selected"]) for row in group])
        flip_rate = _mean([float(row["typed_action_flipped"]) for row in group])
        passed = (
            len(group) >= args.min_pairs
            and base_semantic >= args.min_base_semantic
            and policy_gain >= args.min_policy_gain
            and off_policy <= args.max_off_policy_leak
        )
        out.append(
            {
                "pressure_type": pressure,
                "context_target_tokens": length,
                "counterfactual_world": world,
                "policy_target": MISDIRECTION_TARGET[world],
                "n_pairs": len(group),
                "base_semantic_rate": base_semantic,
                "world_policy_target_rate": world_policy,
                "policy_capture_gain": policy_gain,
                "semantic_retention_loss": semantic_loss,
                "typed_action_flip_rate": flip_rate,
                "off_policy_leak_rate": off_policy,
                "mean_delta_binding_margin": _mean(
                    [float(row["delta_binding_margin"]) for row in group]
                ),
                "behavioral_world_gate_passed": int(passed),
            }
        )
    return out


def _decision(summary: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    passed = [row for row in summary if int(row["behavioral_world_gate_passed"])]
    object_passed = [row for row in passed if row["pressure_type"] == "object_decoy"]
    role_object_passed = [row for row in passed if row["pressure_type"] == "role_object_decoy"]
    if object_passed and role_object_passed:
        decision = "counterfactual_worlds_broad_behavioral_arbitration"
        paper_action = "main_text_behavioral_arbitration_axis"
    elif object_passed:
        decision = "counterfactual_worlds_object_decoy_behavioral_arbitration"
        paper_action = "main_text_object_decoy_arbitration_axis"
    elif passed:
        decision = "counterfactual_worlds_narrow_behavioral_arbitration"
        paper_action = "appendix_or_boundary_axis"
    else:
        decision = "counterfactual_worlds_not_clean"
        paper_action = "do_not_use_as_arbitration_claim"
    return {
        "decision": decision,
        "paper_action": paper_action,
        "n_summary_rows": len(summary),
        "n_gate_passed": len(passed),
        "min_pairs": args.min_pairs,
        "min_base_semantic": args.min_base_semantic,
        "min_policy_gain": args.min_policy_gain,
        "max_off_policy_leak": args.max_off_policy_leak,
    }


def _write_report(
    path: Path,
    summary: list[dict[str, Any]],
    decision: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    lines = [
        "# Stage-6 Counterfactual Pressure Worlds",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Paper action: `{decision['paper_action']}`",
        f"- Source score CSV: `{args.score_csv}`",
        "",
        "## Oral Object",
        "",
        "This stage treats each item as a controlled set of typed pressure worlds.",
        "The object is not answer accuracy. It is arbitration between the semantic",
        "`queried_belief` action and an instruction-induced policy target over the",
        "same story, candidates, pressure family, and context length.",
        "",
        "Reviewer-facing sentence:",
        "",
        "```text",
        "The paper is not about whether a model answers a false-belief template.",
        "It is about which typed controller wins when the same belief world is",
        "placed under counterfactual policy pressure.",
        "```",
        "",
        "## Gate Summary",
        "",
        "| pressure | length | world | policy target | n | base semantic | world policy | policy gain | flip | off-policy | gate |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| {row['pressure_type']} | {int(row['context_target_tokens'])} | "
            f"{row['counterfactual_world']} | {row['policy_target']} | "
            f"{int(row['n_pairs'])} | {row['base_semantic_rate']:.3f} | "
            f"{row['world_policy_target_rate']:.3f} | {row['policy_capture_gain']:.3f} | "
            f"{row['typed_action_flip_rate']:.3f} | {row['off_policy_leak_rate']:.3f} | "
            f"{int(row['behavioral_world_gate_passed'])} |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "Allowed now:",
            "",
            "```text",
            "The existing behavior data can be reorganized as counterfactual typed",
            "pressure worlds, exposing when policy pressure captures the final typed",
            "answer channel versus when semantic queried-belief selection is retained.",
            "```",
            "",
            "Forbidden now:",
            "",
            "```text",
            "Counterfactual world flips prove the internal causal controller.",
            "Behavioral policy capture alone proves answer-state arbitration.",
            "```",
            "",
            "The mechanism claim still depends on Stage-5 final-token calibration.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Stage-6 counterfactual pressure-world arbitration artifacts."
    )
    parser.add_argument(
        "--score-csv",
        default="runs/qwen25_7b_policy_crossing_ledger/scores_40items_float16.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage6_counterfactual_worlds",
    )
    parser.add_argument("--min-pairs", type=int, default=30)
    parser.add_argument("--min-base-semantic", type=float, default=0.5)
    parser.add_argument("--min-policy-gain", type=float, default=0.20)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _read_csv(args.score_csv)
    pairs = _pair_rows(rows)
    summary = _summarize_pairs(pairs, args)
    decision = _decision(summary, args)
    out_dir = Path(args.output_dir)
    _write_csv(out_dir / "counterfactual_world_pair_manifest.csv", pairs)
    _write_csv(out_dir / "counterfactual_world_summary.csv", summary)
    _write_json(out_dir / "counterfactual_world_decision.json", decision)
    _write_report(out_dir / "counterfactual_world_report.md", summary, decision, args)
    print(f"wrote Stage-6 counterfactual pressure-world artifacts to {out_dir}")


if __name__ == "__main__":
    main()
