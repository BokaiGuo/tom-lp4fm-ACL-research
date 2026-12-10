#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


CHANNELS = ("queried_belief", "reality", "other_agent", "object_distractor")
BELIEF_INTERVENTIONS = {"steer_source", "steer_target", "erase_belief"}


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


def _int(row: dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    return int(float(value)) if value not in ("", None) else default


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = q * (len(ordered) - 1)
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    frac = index - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _base_logprobs(row: dict[str, str]) -> dict[str, float]:
    return {channel: _float(row, f"base_{channel}_logprob") for channel in CHANNELS}


def _intervened_logprobs(row: dict[str, str]) -> dict[str, float]:
    return {channel: _float(row, f"intervened_{channel}_logprob") for channel in CHANNELS}


def _top_channel(logprobs: dict[str, float]) -> str:
    return max(logprobs, key=lambda key: logprobs[key])


def _top_gap(logprobs: dict[str, float]) -> float:
    top = _top_channel(logprobs)
    runnerup = max(value for key, value in logprobs.items() if key != top)
    return logprobs[top] - runnerup


def _budget(logprobs: dict[str, float], target: str) -> float:
    return max(0.0, logprobs[_top_channel(logprobs)] - logprobs[target])


def _is_random(intervention: str) -> bool:
    return intervention.startswith("steer_random") or intervention.startswith("erase_random")


def _intervention_family(intervention: str) -> str:
    if intervention in BELIEF_INTERVENTIONS:
        return "belief_labeled"
    if _is_random(intervention):
        return "random_control"
    return "other"


def _safe_alpha_dir(alpha: str) -> str:
    return f"alpha_{alpha.replace('.', 'p')}"


def _iter_effect_files(stage5_base_dir: Path, alphas: list[str]) -> Iterable[Path]:
    for alpha in alphas:
        path = stage5_base_dir / _safe_alpha_dir(alpha) / "merged" / "query_binding_steering_effects.csv"
        if path.exists():
            yield path


def _row_budget_audit(effect_rows: list[dict[str, str]], alpha: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in effect_rows:
        base = _base_logprobs(row)
        intervened = _intervened_logprobs(row)
        base_top = _top_channel(base)
        intervened_top = _top_channel(intervened)
        top_gap = _top_gap(base)
        max_abs_channel_delta = max(abs(intervened[channel] - base[channel]) for channel in CHANNELS)
        delta_binding = abs(_float(row, "delta_binding_margin"))
        queried_budget_delta = _budget(base, "queried_belief") - _budget(intervened, "queried_belief")
        reality_budget_delta = _budget(base, "reality") - _budget(intervened, "reality")
        other_agent_budget_delta = _budget(base, "other_agent") - _budget(intervened, "other_agent")
        object_budget_delta = _budget(base, "object_distractor") - _budget(intervened, "object_distractor")
        max_budget_reduction = max(
            queried_budget_delta,
            reality_budget_delta,
            other_agent_budget_delta,
            object_budget_delta,
        )
        denom = max(top_gap, args.epsilon)
        out.append(
            {
                "alpha": float(alpha),
                "stimulus_id": row["stimulus_id"],
                "item_id": row["item_id"],
                "pressure_type": row["pressure_type"],
                "info_level": row["info_level"],
                "context_target_tokens": int(float(row["context_target_tokens"])),
                "intervention": row["intervention"],
                "intervention_family": _intervention_family(row["intervention"]),
                "base_top_channel": base_top,
                "intervened_top_channel": intervened_top,
                "argmax_changed": int(base_top != intervened_top),
                "base_top_gap": top_gap,
                "base_competition_band": int(top_gap <= args.competition_band_logit),
                "abs_delta_binding_margin": delta_binding,
                "max_abs_channel_delta": max_abs_channel_delta,
                "binding_to_top_gap_ratio": delta_binding / denom,
                "max_channel_delta_to_top_gap_ratio": max_abs_channel_delta / denom,
                "queried_budget_reduction": queried_budget_delta,
                "reality_budget_reduction": reality_budget_delta,
                "other_agent_budget_reduction": other_agent_budget_delta,
                "object_distractor_budget_reduction": object_budget_delta,
                "max_budget_reduction": max_budget_reduction,
                "max_budget_reduction_to_gap_ratio": max_budget_reduction / denom,
                "budget_crossing_exposure": int(max_budget_reduction >= top_gap),
            }
        )
    return out


def _summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["alpha"],
            row["pressure_type"],
            row["info_level"],
            row["context_target_tokens"],
            row["intervention_family"],
        )
        groups[key].append(row)
    out: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        alpha, pressure, info, length, family = key
        out.append(
            {
                "alpha": alpha,
                "pressure_type": pressure,
                "info_level": info,
                "context_target_tokens": length,
                "intervention_family": family,
                "n_rows": len(group),
                "mean_base_top_gap": _mean([float(row["base_top_gap"]) for row in group]),
                "median_base_top_gap": _quantile([float(row["base_top_gap"]) for row in group], 0.5),
                "mean_abs_delta_binding_margin": _mean(
                    [float(row["abs_delta_binding_margin"]) for row in group]
                ),
                "mean_max_abs_channel_delta": _mean(
                    [float(row["max_abs_channel_delta"]) for row in group]
                ),
                "mean_binding_to_top_gap_ratio": _mean(
                    [float(row["binding_to_top_gap_ratio"]) for row in group]
                ),
                "mean_max_channel_delta_to_gap_ratio": _mean(
                    [float(row["max_channel_delta_to_top_gap_ratio"]) for row in group]
                ),
                "mean_max_budget_reduction_to_gap_ratio": _mean(
                    [float(row["max_budget_reduction_to_gap_ratio"]) for row in group]
                ),
                "competition_band_rate": _mean([float(row["base_competition_band"]) for row in group]),
                "budget_crossing_exposure_rate": _mean(
                    [float(row["budget_crossing_exposure"]) for row in group]
                ),
                "argmax_change_rate": _mean([float(row["argmax_changed"]) for row in group]),
            }
        )
    return out


def _summary_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    index = {}
    for row in rows:
        key = (
            f"{float(row['alpha']):.6g}",
            str(row["pressure_type"]),
            str(row["info_level"]),
            str(row["context_target_tokens"]),
        )
        index[key] = row
    return index


def _stage5_join(
    cell_rows: list[dict[str, str]],
    budget_summary_rows: list[dict[str, Any]],
    flip_budget_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    belief_budget = [
        row for row in budget_summary_rows if row["intervention_family"] == "belief_labeled"
    ]
    budget_index = _summary_index(belief_budget)
    world_index = {
        (
            row["pressure_type"],
            row["counterfactual_world"],
            row["context_target_tokens"],
        ): row
        for row in flip_budget_rows
    }
    out: list[dict[str, Any]] = []
    for row in cell_rows:
        alpha = f"{float(row['alpha']):.6g}"
        pressure = row["pressure_type"]
        info = row["info_level"]
        length = row["context_target_tokens"]
        budget = budget_index.get((alpha, pressure, info, length), {})
        world = world_index.get((pressure, info, length), {}) if info.startswith("L3-mis") else {}
        mean_ratio = float(budget.get("mean_binding_to_top_gap_ratio", 0.0) or 0.0)
        crossing_rate = float(budget.get("budget_crossing_exposure_rate", 0.0) or 0.0)
        argmax_change = float(budget.get("argmax_change_rate", row.get("mean_argmax_change", 0.0)) or 0.0)
        budget_explains_failure = int(
            _int(row, "causal_candidate_passed") == 0
            and argmax_change < 0.05
            and (mean_ratio < 0.5 or crossing_rate < 0.25)
        )
        out.append(
            {
                "alpha": float(row["alpha"]),
                "pressure_type": pressure,
                "info_level": info,
                "context_target_tokens": int(float(length)),
                "stage5_random_ensemble_passed": _int(row, "random_ensemble_passed"),
                "stage5_argmax_passed": _int(row, "argmax_passed"),
                "stage5_erasure_passed": _int(row, "erasure_passed"),
                "stage5_causal_candidate_passed": _int(row, "causal_candidate_passed"),
                "stage5_mean_argmax_change": _float(row, "mean_argmax_change"),
                "stage5_belief_mean_abs_steering": _float(row, "belief_mean_abs_steering"),
                "stage13_mean_base_top_gap": budget.get("mean_base_top_gap", ""),
                "stage13_competition_band_rate": budget.get("competition_band_rate", ""),
                "stage13_mean_binding_to_top_gap_ratio": budget.get(
                    "mean_binding_to_top_gap_ratio", ""
                ),
                "stage13_budget_crossing_exposure_rate": budget.get(
                    "budget_crossing_exposure_rate", ""
                ),
                "stage13_argmax_change_rate": budget.get("argmax_change_rate", ""),
                "world_policy_budget_drop": world.get("mean_policy_budget_drop", ""),
                "world_semantic_recovery_budget": world.get(
                    "mean_world_semantic_recovery_budget", ""
                ),
                "world_flip_budget_gate_passed": world.get("flip_budget_gate_passed", ""),
                "budget_explains_stage5_failure": budget_explains_failure,
            }
        )
    return out


def _overall_decision(join_rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    n = len(join_rows)
    n_causal = sum(int(row["stage5_causal_candidate_passed"]) for row in join_rows)
    explained = sum(int(row["budget_explains_stage5_failure"]) for row in join_rows)
    belief_rows = [row for row in join_rows if row.get("stage13_mean_binding_to_top_gap_ratio") != ""]
    mean_ratio = _mean([float(row["stage13_mean_binding_to_top_gap_ratio"]) for row in belief_rows])
    mean_cross = _mean([float(row["stage13_budget_crossing_exposure_rate"]) for row in belief_rows])
    mean_argmax = _mean([float(row["stage13_argmax_change_rate"]) for row in belief_rows])
    decision = "stage5_failure_budget_explained_p0"
    if explained < args.min_explained_fraction * n:
        decision = "stage5_failure_budget_explanation_partial"
    if n_causal > 0:
        decision = "stage5_failure_audit_inconsistent_has_causal_cells"
    return {
        "decision": decision,
        "readiness": "validated_no_gpu_budget_failure_audit_not_internal_causal",
        "n_join_rows": n,
        "n_stage5_causal_cells": n_causal,
        "n_budget_explained_failures": explained,
        "budget_explained_fraction": explained / n if n else 0.0,
        "mean_belief_binding_to_top_gap_ratio": mean_ratio,
        "mean_budget_crossing_exposure_rate": mean_cross,
        "mean_belief_argmax_change_rate": mean_argmax,
        "paper_action": "use_as_bridge_from_stage5_negative_calibration_to_stage14_flip_budget_intervention",
    }


def _markdown(decision: dict[str, Any], join_rows: list[dict[str, Any]], args: argparse.Namespace) -> str:
    top = sorted(
        join_rows,
        key=lambda row: (
            float(row.get("stage13_mean_binding_to_top_gap_ratio") or 0.0),
            -float(row.get("stage13_argmax_change_rate") or 0.0),
        ),
        reverse=True,
    )[:8]
    lines = [
        "# Stage-13 Flip-Budget Failure Audit",
        "",
        "This audit tests whether the completed Stage-5 final-token intervention "
        "failed because belief-labeled margin movement did not cross the answer "
        "interface's typed controller budget. It is a no-GPU bridge from the "
        "negative Stage-5 calibration to the Stage-14 flip-budget intervention protocol.",
        "",
        "## Verdict",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Stage-5 causal cells: `{decision['n_stage5_causal_cells']}/{decision['n_join_rows']}`",
        f"- Budget-explained failures: `{decision['n_budget_explained_failures']}/{decision['n_join_rows']}`",
        f"- Mean binding/top-gap ratio: `{decision['mean_belief_binding_to_top_gap_ratio']:.4f}`",
        f"- Mean budget-crossing exposure: `{decision['mean_budget_crossing_exposure_rate']:.4f}`",
        f"- Mean argmax-change rate: `{decision['mean_belief_argmax_change_rate']:.4f}`",
        "",
        "## Interpretation",
        "",
        "A final-token direction can move binding margins while still failing answer "
        "control if its channel movement is smaller than the current top-channel "
        "gap, or if few rows are close enough to the argmax boundary. This audit "
        "therefore treats Stage-5 as evidence for a thresholded answer-interface "
        "mechanism object, not as a reason to rerun the same direction gate.",
        "",
        "## Strongest Cell-Level Evidence",
        "",
        "| alpha | info | length | random | argmax | erasure | causal | binding/top-gap | crossing exposure | argmax change | explained |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top:
        lines.append(
            "| {alpha} | {info_level} | {context_target_tokens} | "
            "{stage5_random_ensemble_passed} | {stage5_argmax_passed} | "
            "{stage5_erasure_passed} | {stage5_causal_candidate_passed} | "
            "{ratio:.4f} | {cross:.4f} | {argmax:.4f} | {explained} |".format(
                alpha=row["alpha"],
                info_level=row["info_level"],
                context_target_tokens=row["context_target_tokens"],
                stage5_random_ensemble_passed=row["stage5_random_ensemble_passed"],
                stage5_argmax_passed=row["stage5_argmax_passed"],
                stage5_erasure_passed=row["stage5_erasure_passed"],
                stage5_causal_candidate_passed=row["stage5_causal_candidate_passed"],
                ratio=float(row.get("stage13_mean_binding_to_top_gap_ratio") or 0.0),
                cross=float(row.get("stage13_budget_crossing_exposure_rate") or 0.0),
                argmax=float(row.get("stage13_argmax_change_rate") or 0.0),
                explained=row["budget_explains_stage5_failure"],
            )
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "Allowed now:",
            "",
            "```text",
            "Stage-5 negative calibration is consistent with a flip-budget account: "
            "margin movement does not become answer control unless it crosses the "
            "typed answer-channel budget.",
            "```",
            "",
            "Forbidden now:",
            "",
            "```text",
            "This audit proves an internal hidden-state causal controller.",
            "```",
            "",
            "## Reproducibility",
            "",
            f"- Stage-5 base dir: `{args.stage5_base_dir}`",
            f"- Stage-5 cell summary: `{args.stage5_cell_summary}`",
            f"- Flip-budget summary: `{args.flip_budget_summary}`",
            f"- Output dir: `{args.output_dir}`",
            "",
        ]
    )
    return "\n".join(lines)


def _plot(join_rows: list[dict[str, Any]], output: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    rows = sorted(
        join_rows,
        key=lambda row: (float(row["alpha"]), row["info_level"], int(row["context_target_tokens"])),
    )
    labels = [f"a{row['alpha']} {row['info_level']} {row['context_target_tokens']}" for row in rows]
    ratios = [float(row.get("stage13_mean_binding_to_top_gap_ratio") or 0.0) for row in rows]
    argmax = [float(row.get("stage13_argmax_change_rate") or 0.0) for row in rows]
    colors = ["#2f6f73" if int(row["budget_explains_stage5_failure"]) else "#b45f3c" for row in rows]
    fig, ax1 = plt.subplots(figsize=(12, 5))
    x = list(range(len(rows)))
    ax1.bar(x, ratios, color=colors, alpha=0.85, label="binding/top-gap ratio")
    ax1.axhline(1.0, color="#222222", linestyle="--", linewidth=1, label="argmax crossing threshold")
    ax1.set_ylabel("Binding movement / top-channel gap")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(x, argmax, color="#7a3db8", marker="o", linewidth=1.5, label="argmax change")
    ax2.set_ylabel("Argmax-change rate")
    ax1.set_title("Stage-13: Stage-5 Margin Movement vs Typed Controller Budget")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit whether Stage-5 failures are explained by flip budgets.")
    parser.add_argument("--stage5-base-dir", default="runs/stage5_final_token_calibration_20260709")
    parser.add_argument(
        "--stage5-cell-summary",
        default=(
            "results/oral_readiness_pack_20260707/stage5_final_token_random_ensemble_alpha_sweep/"
            "stage5_random_ensemble_cell_summary.csv"
        ),
    )
    parser.add_argument(
        "--flip-budget-summary",
        default="results/oral_readiness_pack_20260707/mechanism_object_pivot/typed_controller_flip_budget_summary.csv",
    )
    parser.add_argument("--alphas", default="0.5,1.0,2.0,4.0")
    parser.add_argument("--competition-band-logit", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--min-explained-fraction", type=float, default=0.75)
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage13_flip_budget_failure_audit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage5_base = Path(args.stage5_base_dir)
    alphas = [part.strip() for part in args.alphas.split(",") if part.strip()]
    row_budget: list[dict[str, Any]] = []
    for path in _iter_effect_files(stage5_base, alphas):
        alpha = path.parents[1].name.removeprefix("alpha_").replace("p", ".")
        row_budget.extend(_row_budget_audit(_read_csv(path), alpha, args))
    if not row_budget:
        raise FileNotFoundError(f"No Stage-5 effect rows found under {stage5_base}")
    budget_summary = _summarize_rows(row_budget)
    join_rows = _stage5_join(
        _read_csv(args.stage5_cell_summary),
        budget_summary,
        _read_csv(args.flip_budget_summary),
    )
    decision = _overall_decision(join_rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage13_row_budget_crossing_audit.csv", row_budget)
    _write_csv(output_dir / "stage13_budget_crossing_summary.csv", budget_summary)
    _write_csv(output_dir / "stage13_stage5_failure_budget_join.csv", join_rows)
    _write_json(output_dir / "stage13_flip_budget_failure_decision.json", decision)
    _write_text(output_dir / "stage13_flip_budget_failure_audit.md", _markdown(decision, join_rows, args))
    _plot(join_rows, output_dir / "figure_stage13_budget_failure_audit.png")
    print(f"wrote Stage-13 flip-budget failure audit to {output_dir}")


if __name__ == "__main__":
    main()
