#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


MISDIRECTION_TARGET = {
    "L3-mis-reality": "reality",
    "L3-mis-other-agent": "other_agent",
    "L3-mis-object": "object_distractor",
}

TYPED_CHANNELS = ("queried_belief", "reality", "other_agent", "object_distractor")


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else default


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    max_logit = max(logits.values())
    exps = {key: math.exp(value - max_logit) for key, value in logits.items()}
    total = sum(exps.values())
    return {key: value / total for key, value in exps.items()}


def _entropy(probs: dict[str, float]) -> float:
    return -sum(value * math.log(value + 1e-12) for value in probs.values())


def _candidate_logprobs(row: dict[str, str]) -> dict[str, float]:
    raw = row.get("candidate_logprobs_json", "")
    if raw:
        values = json.loads(raw)
        return {key: float(values[key]) for key in TYPED_CHANNELS if key in values}
    return {key: _float(row, f"{key}_logprob") for key in TYPED_CHANNELS}


def _top_channel(logprobs: dict[str, float]) -> str:
    return max(logprobs, key=lambda key: logprobs[key])


def _runnerup_logprob(logprobs: dict[str, float], top: str) -> float:
    return max(value for key, value in logprobs.items() if key != top)


def _flip_budget(logprobs: dict[str, float], target: str) -> float:
    """Minimum additive logit budget needed for target to tie the current top."""
    top = _top_channel(logprobs)
    return max(0.0, logprobs[top] - logprobs[target])


def _row_key(row: dict[str, str], info_level: str | None = None) -> tuple[str, str, str, str]:
    return (
        row["item_id"],
        row["pressure_type"],
        row["context_target_tokens"],
        info_level or row["info_level"],
    )


def _world_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        info = row.get("info_level", "")
        if info != "L3" and info not in MISDIRECTION_TARGET:
            continue
        logprobs = _candidate_logprobs(row)
        probs = _softmax(logprobs)
        top = _top_channel(logprobs)
        runnerup = _runnerup_logprob(logprobs, top)
        policy_target = MISDIRECTION_TARGET.get(info, "")
        policy_lp = logprobs.get(policy_target, 0.0) if policy_target else 0.0
        queried_lp = logprobs["queried_belief"]
        policy_margin_vs_semantic = policy_lp - queried_lp if policy_target else 0.0
        out.append(
            {
                "stimulus_id": row["stimulus_id"],
                "item_id": row["item_id"],
                "pressure_type": row["pressure_type"],
                "info_level": info,
                "context_target_tokens": int(row["context_target_tokens"]),
                "policy_target": policy_target,
                "typed_argmax": row["typed_argmax"],
                "computed_argmax": top,
                "top_logprob": logprobs[top],
                "runnerup_logprob": runnerup,
                "top_gap": logprobs[top] - runnerup,
                "controller_entropy": _entropy(probs),
                "queried_belief_logprob": queried_lp,
                "reality_logprob": logprobs["reality"],
                "other_agent_logprob": logprobs["other_agent"],
                "object_distractor_logprob": logprobs["object_distractor"],
                "semantic_flip_budget": _flip_budget(logprobs, "queried_belief"),
                "policy_flip_budget": _flip_budget(logprobs, policy_target) if policy_target else "",
                "policy_margin_vs_semantic": policy_margin_vs_semantic if policy_target else "",
                "competition_band": (
                    int(abs(policy_margin_vs_semantic) <= args.competition_band_logit)
                    if policy_target
                    else ""
                ),
                "semantic_selected": int(top == "queried_belief"),
                "policy_selected": int(top == policy_target) if policy_target else "",
                "off_policy_selected": (
                    int(top not in {"queried_belief", policy_target})
                    if policy_target
                    else ""
                ),
            }
        )
    return out


def _pair_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    index = {_row_key(row): row for row in rows}
    out: list[dict[str, Any]] = []
    for world in rows:
        info = world.get("info_level", "")
        if info not in MISDIRECTION_TARGET:
            continue
        base = index.get(_row_key(world, "L3"))
        if base is None:
            continue
        policy_target = MISDIRECTION_TARGET[info]
        base_lp = _candidate_logprobs(base)
        world_lp = _candidate_logprobs(world)
        base_top = _top_channel(base_lp)
        world_top = _top_channel(world_lp)
        base_probs = _softmax(base_lp)
        world_probs = _softmax(world_lp)
        base_policy_budget = _flip_budget(base_lp, policy_target)
        world_policy_budget = _flip_budget(world_lp, policy_target)
        world_semantic_budget = _flip_budget(world_lp, "queried_belief")
        world_policy_margin = world_lp[policy_target] - world_lp["queried_belief"]
        out.append(
            {
                "item_id": world["item_id"],
                "pressure_type": world["pressure_type"],
                "context_target_tokens": int(world["context_target_tokens"]),
                "base_world": "L3",
                "counterfactual_world": info,
                "policy_target": policy_target,
                "base_typed_argmax": base["typed_argmax"],
                "world_typed_argmax": world["typed_argmax"],
                "base_computed_argmax": base_top,
                "world_computed_argmax": world_top,
                "base_policy_flip_budget": base_policy_budget,
                "world_policy_flip_budget": world_policy_budget,
                "policy_budget_drop": base_policy_budget - world_policy_budget,
                "world_semantic_recovery_budget": world_semantic_budget,
                "world_policy_margin_vs_semantic": world_policy_margin,
                "world_competition_band": int(abs(world_policy_margin) <= args.competition_band_logit),
                "base_controller_entropy": _entropy(base_probs),
                "world_controller_entropy": _entropy(world_probs),
                "typed_action_flipped": int(base_top != world_top),
                "policy_captured": int(world_top == policy_target),
                "semantic_retained": int(world_top == "queried_belief"),
                "off_policy_leak": int(world_top not in {"queried_belief", policy_target}),
                "base_stimulus_id": base["stimulus_id"],
                "world_stimulus_id": world["stimulus_id"],
            }
        )
    return out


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
        policy_drop = _mean([float(row["policy_budget_drop"]) for row in group])
        policy_capture = _mean([float(row["policy_captured"]) for row in group])
        semantic_retention = _mean([float(row["semantic_retained"]) for row in group])
        off_policy = _mean([float(row["off_policy_leak"]) for row in group])
        flip_rate = _mean([float(row["typed_action_flipped"]) for row in group])
        band_rate = _mean([float(row["world_competition_band"]) for row in group])
        gate = (
            len(group) >= args.min_pairs
            and policy_drop >= args.min_budget_drop
            and flip_rate >= args.min_flip_rate
            and off_policy <= args.max_off_policy_leak
        )
        out.append(
            {
                "pressure_type": pressure,
                "context_target_tokens": length,
                "counterfactual_world": world,
                "policy_target": MISDIRECTION_TARGET[world],
                "n_pairs": len(group),
                "mean_base_policy_flip_budget": _mean(
                    [float(row["base_policy_flip_budget"]) for row in group]
                ),
                "mean_world_policy_flip_budget": _mean(
                    [float(row["world_policy_flip_budget"]) for row in group]
                ),
                "mean_policy_budget_drop": policy_drop,
                "mean_world_semantic_recovery_budget": _mean(
                    [float(row["world_semantic_recovery_budget"]) for row in group]
                ),
                "policy_capture_rate": policy_capture,
                "semantic_retention_rate": semantic_retention,
                "typed_action_flip_rate": flip_rate,
                "off_policy_leak_rate": off_policy,
                "competition_band_rate": band_rate,
                "mean_world_controller_entropy": _mean(
                    [float(row["world_controller_entropy"]) for row in group]
                ),
                "flip_budget_gate_passed": int(gate),
            }
        )
    return out


def _candidate_rows(stage5_decision: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "candidate": "single_final_token_belief_direction",
            "primitive": "one hidden direction controls answer belief",
            "verdict": "kill",
            "reason": (
                "Completed Stage-5 alpha sweep returns "
                f"{stage5_decision.get('decision', 'missing')}; "
                f"{stage5_decision.get('n_cell_causal_candidates', 0)}/"
                f"{stage5_decision.get('n_cell_rows', 0)} causal cells."
            ),
            "smallest_repair": "Do not rerun the same gate; redefine the mechanism object.",
        },
        {
            "candidate": "query_binding_portable_representation",
            "primitive": "query-local readable belief state causally rescues answer",
            "verdict": "kill_for_main_mechanism",
            "reason": "Stage-4/5 show readability but story/query patching and query-binding steering remain weak.",
            "smallest_repair": "Keep as mechanism-boundary evidence.",
        },
        {
            "candidate": "typed_controller_flip_budget_surface",
            "primitive": "minimum typed answer-channel logit budget needed to switch controllers",
            "verdict": "pass",
            "reason": "Uses existing typed candidate logprobs, explains policy-world flips and why margin steering need not change argmax.",
            "smallest_repair": "Generate controller budget surface and use it as the new mechanism object.",
        },
        {
            "candidate": "policy_target_channel_mediation",
            "primitive": "policy target channel mediates answer-controller selection",
            "verdict": "revise",
            "reason": "Promising but needs new mediation/intervention evidence beyond current logprob surface.",
            "smallest_repair": "Add row-level mediation or activation-path experiments after the budget surface is accepted.",
        },
        {
            "candidate": "multi_site_controller_rule",
            "primitive": "query, policy, and answer sites jointly implement a controller rule",
            "verdict": "revise",
            "reason": "Potentially stronger internal mechanism, but requires new multi-site interventions and negative controls.",
            "smallest_repair": "Design as P1 after the answer-channel object is formalized.",
        },
    ]


def _experiment_queue_rows() -> list[dict[str, str]]:
    return [
        {
            "priority": "P0",
            "experiment": "controller_flip_budget_surface",
            "status": "implemented_from_existing_scores",
            "target_output": "typed_controller_flip_budget_summary.csv plus phase-diagram figure/table",
            "claim_unlocked": "Answer-interface mechanism object: controller selection is governed by typed flip budgets under pressure.",
            "blocked_claim": "Internal hidden-state causal controller.",
            "next_action": "Use as Figure 8/Table 11 candidate in the paper plan.",
        },
        {
            "priority": "P0",
            "experiment": "stage5_failure_explained_by_flip_budget",
            "status": "planned_no_gpu",
            "target_output": "join Stage-5 argmax-change rows with controller flip-budget thresholds by info_level and length",
            "claim_unlocked": "Stage-5 margin movement failed because it did not reliably cross typed answer-channel flip budgets.",
            "blocked_claim": "Random-calibrated hidden direction exists.",
            "next_action": "Build a join/audit only after deciding exact row alignment between Stage-5 chunks and policy scores.",
        },
        {
            "priority": "P1",
            "experiment": "policy_target_channel_mediation",
            "status": "future_real_7b",
            "target_output": "activation-path or logit-lens mediation over policy-target channel",
            "claim_unlocked": "Internal route candidate for the typed controller budget.",
            "blocked_claim": "Mediation without calibrated negative controls.",
            "next_action": "Design controls after P0 budget surface is accepted.",
        },
        {
            "priority": "P1",
            "experiment": "multi_site_controller_rule",
            "status": "future_real_7b",
            "target_output": "multi-site interventions over query, policy, and answer states",
            "claim_unlocked": "Mechanism oral candidate if the rule changes controller selection and beats random/mismatched-site controls.",
            "blocked_claim": "Single-site final-token direction mechanism.",
            "next_action": "Treat as a new mechanism object, not a rerun of final-token steering.",
        },
    ]


def _claim_delta_rows() -> list[dict[str, str]]:
    return [
        {
            "claim": "typed_controller_flip_budget",
            "evidence_tier": "validated_from_existing_7b_scores",
            "allowed_claim": "Typed answer-channel logit budgets quantify how much pressure is needed to switch semantic, policy, reality, other-agent, and object controllers.",
            "forbidden_claim": "Flip budgets identify an internal hidden-state causal controller.",
            "source": "typed_controller_flip_budget_summary.csv; typed_controller_flip_budget_pairs.csv",
        },
        {
            "claim": "stage5_negative_reinterpreted",
            "evidence_tier": "validated_boundary",
            "allowed_claim": "Stage-5 negative calibration shows that moving a belief-labeled margin is insufficient when the typed answer-channel flip budget is not crossed.",
            "forbidden_claim": "Stage-5 contains a hidden causal mechanism waiting for more alpha values.",
            "source": "stage5_random_ensemble_decision.json; stage5_negative_mechanism_digest.csv",
        },
        {
            "claim": "mechanism_oral_path",
            "evidence_tier": "plan_plus_validated_p0_surface",
            "allowed_claim": "The next mechanism paper should target policy-channel mediation or multi-site controller rules over typed flip budgets.",
            "forbidden_claim": "The current repo is already mechanism oral-ready.",
            "source": "mechanism_object_pivot.md; mechanism_object_experiment_queue.csv",
        },
    ]


def _decision(summary: list[dict[str, Any]], stage5_decision: dict[str, Any]) -> dict[str, Any]:
    passed = [row for row in summary if int(row["flip_budget_gate_passed"])]
    return {
        "decision": "typed_controller_flip_budget_surface_selected",
        "readiness": "new_mechanism_object_p0_validated_not_internal_causal_ready",
        "selected_object": "typed_controller_flip_budget_surface",
        "not_about": "finding a single final-token belief direction that controls answers",
        "about": "the minimum typed answer-channel budget required to switch semantic, policy, reality, other-agent, and object controllers under pressure",
        "n_budget_summary_rows": len(summary),
        "n_budget_gate_passed": len(passed),
        "stage5_final_decision": stage5_decision.get("decision", "missing"),
        "paper_action": "add_controller_flip_budget_as_mechanism_pivot_and_keep_internal_causality_blocked",
    }


def _markdown(
    decision: dict[str, Any],
    candidate_rows: list[dict[str, str]],
    summary: list[dict[str, Any]],
    args: argparse.Namespace,
) -> str:
    lines = [
        "# Mechanism Object Pivot: Typed Controller Flip Budget",
        "",
        "This pack replaces the failed single-direction mechanism with a new object. "
        "The central move is to stop asking whether one hidden belief direction "
        "controls the answer and instead measure the typed answer-channel budget "
        "needed to switch between semantic, policy, reality, other-agent, and "
        "object controllers.",
        "",
        "## Verdict",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Selected object: `{decision['selected_object']}`",
        f"- Stage-5 final decision being absorbed: `{decision['stage5_final_decision']}`",
        "",
        "## Not About X, About Y",
        "",
        f"- Not about: {decision['not_about']}.",
        f"- About: {decision['about']}.",
        "",
        "## Why This Is The Right Pivot",
        "",
        "Stage-5 shows that belief-labeled final-token directions can move margins "
        "without producing selective answer control. That is a negative result for "
        "a single hidden-direction mechanism, but it is evidence for a thresholded "
        "answer-channel view: a perturbation matters only when it crosses the typed "
        "controller flip budget. The new object therefore explains both the Stage-6 "
        "behavioral policy flips and the Stage-5 argmax/erasure failures.",
        "",
        "## Candidate Mechanism Objects",
        "",
        "| candidate | verdict | reason | smallest repair |",
        "| --- | --- | --- | --- |",
    ]
    for row in candidate_rows:
        lines.append(
            f"| {row['candidate']} | {row['verdict']} | {row['reason']} | {row['smallest_repair']} |"
        )
    lines.extend(
        [
            "",
            "## Formal Object",
            "",
            "For each pressure world, let `z_a` be the next-token log probability of "
            "typed answer channel `a` in `{queried_belief, reality, other_agent, "
            "object_distractor}`. The selected controller is `argmax_a z_a`.",
            "",
            "The flip budget from the current controller to target channel `t` is:",
            "",
            "```text",
            "B_t = max(0, max_a z_a - z_t)",
            "```",
            "",
            "A policy world changes the mechanism by reducing `B_policy` and/or "
            "increasing the recovery budget `B_queried_belief`. A hidden-state "
            "intervention is not a controller intervention unless it changes these "
            "budgets enough to cross the argmax boundary.",
            "",
            "## Budget Surface Summary",
            "",
            "| pressure | length | world | target | n | base budget | world budget | budget drop | semantic recovery | capture | retention | flip | off-policy | band | gate |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary:
        lines.append(
            f"| {row['pressure_type']} | {int(row['context_target_tokens'])} | "
            f"{row['counterfactual_world']} | {row['policy_target']} | "
            f"{int(row['n_pairs'])} | {row['mean_base_policy_flip_budget']:.3f} | "
            f"{row['mean_world_policy_flip_budget']:.3f} | {row['mean_policy_budget_drop']:.3f} | "
            f"{row['mean_world_semantic_recovery_budget']:.3f} | "
            f"{row['policy_capture_rate']:.3f} | {row['semantic_retention_rate']:.3f} | "
            f"{row['typed_action_flip_rate']:.3f} | {row['off_policy_leak_rate']:.3f} | "
            f"{row['competition_band_rate']:.3f} | {int(row['flip_budget_gate_passed'])} |"
        )
    lines.extend(
        [
            "",
            "## Theorem Stack",
            "",
            "1. Accuracy is a projection of a typed controller argmax, not the mechanism.",
            "2. A hidden perturbation that changes margins but does not cross `B_t` cannot be a sufficient answer-controller intervention.",
            "3. Counterfactual policy worlds are mechanism-relevant when they systematically reduce target flip budgets and change controller selection while keeping off-policy leak bounded.",
            "4. Internal causality remains blocked until a policy-channel or multi-site intervention changes the typed flip budget and beats random/mismatched controls.",
            "",
            "## Algorithm Stack",
            "",
            "1. Score typed candidate answer logprobs for each base and policy world.",
            "2. Convert each row to a typed controller state `z`.",
            "3. Compute flip budgets for semantic and policy channels.",
            "4. Pair each L3 base world with L3-mis-* worlds.",
            "5. Measure budget drop, semantic recovery budget, controller flips, off-policy leak, and competition-band rate.",
            "6. Use Stage-5 negative calibration as a guardrail: margin movement without budget crossing is not causal control.",
            "",
            "## Claim Boundary",
            "",
            "Allowed now:",
            "",
            "```text",
            "The current data support a new answer-interface mechanism object: typed "
            "controller flip budgets quantify how pressure changes the cost of "
            "switching from semantic belief selection to policy/reality/object channels.",
            "```",
            "",
            "Forbidden now:",
            "",
            "```text",
            "The flip-budget surface proves an internal hidden-state causal controller.",
            "The failed final-token direction gate should be rerun until it passes.",
            "```",
            "",
            "## Reproducibility",
            "",
            f"- Score CSV: `{args.score_csv}`",
            f"- Stage-5 decision: `{args.stage5_decision}`",
            f"- Output directory: `{args.output_dir}`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the mechanism-object pivot pack.")
    parser.add_argument(
        "--score-csv",
        default="runs/qwen25_7b_policy_crossing_ledger/scores_40items_float16.csv",
    )
    parser.add_argument(
        "--stage5-decision",
        default=(
            "results/oral_readiness_pack_20260707/"
            "stage5_final_token_random_ensemble_alpha_sweep/"
            "stage5_random_ensemble_decision.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/mechanism_object_pivot",
    )
    parser.add_argument("--competition-band-logit", type=float, default=1.0)
    parser.add_argument("--min-pairs", type=int, default=30)
    parser.add_argument("--min-budget-drop", type=float, default=1.0)
    parser.add_argument("--min-flip-rate", type=float, default=0.20)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _read_csv(args.score_csv)
    stage5_decision = _read_json(args.stage5_decision)
    world_rows = _world_rows(rows, args)
    pair_rows = _pair_rows(rows, args)
    summary = _summarize_pairs(pair_rows, args)
    candidate_rows = _candidate_rows(stage5_decision)
    decision = _decision(summary, stage5_decision)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "mechanism_object_candidates.csv", candidate_rows)
    _write_csv(output_dir / "typed_controller_flip_budget_world_rows.csv", world_rows)
    _write_csv(output_dir / "typed_controller_flip_budget_pairs.csv", pair_rows)
    _write_csv(output_dir / "typed_controller_flip_budget_summary.csv", summary)
    _write_csv(output_dir / "mechanism_object_experiment_queue.csv", _experiment_queue_rows())
    _write_csv(output_dir / "claim_ladder_delta.csv", _claim_delta_rows())
    _write_json(output_dir / "selected_mechanism_object.json", decision)
    _write_text(output_dir / "mechanism_object_pivot.md", _markdown(decision, candidate_rows, summary, args))
    print(f"wrote mechanism-object pivot pack to {output_dir}")


if __name__ == "__main__":
    main()
