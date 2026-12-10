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


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else default


def _row_by(rows: list[dict[str, str]], key: str, value: str) -> dict[str, str] | None:
    for row in rows:
        if row.get(key) == value:
            return row
    return None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _summarize_effects(summary_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for row in summary_rows:
        out.append(
            {
                "pressure_type": row["pressure_type"],
                "info_level": row["info_level"],
                "context_target_tokens": int(row["context_target_tokens"]),
                "intervention": row["intervention"],
                "n": int(row["n"]),
                "mean_delta_binding_margin": _float(row, "mean_delta_binding_margin"),
                "se_delta_binding_margin": _float(row, "se_delta_binding_margin"),
                "mean_delta_queried_belief_logprob": _float(
                    row, "mean_delta_queried_belief_logprob"
                ),
                "mean_delta_reality_logprob": _float(row, "mean_delta_reality_logprob"),
                "mean_delta_other_agent_logprob": _float(
                    row, "mean_delta_other_agent_logprob"
                ),
                "mean_delta_object_distractor_logprob": _float(
                    row, "mean_delta_object_distractor_logprob"
                ),
                "changed_argmax_rate": _float(row, "changed_argmax_rate"),
            }
        )
    return out


def _compute_decision(
    probe: dict[str, Any],
    overview: list[dict[str, str]],
    summary: list[dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    by_name = {row["intervention"]: row for row in overview}
    source = by_name.get("steer_source", {})
    target = by_name.get("steer_target", {})
    random_steer = by_name.get("steer_random", {})
    erase = by_name.get("erase_belief", {})
    random_erase = by_name.get("erase_random", {})

    source_delta = _float(source, "mean_delta_binding_margin")
    target_delta = _float(target, "mean_delta_binding_margin")
    random_steer_delta = _float(random_steer, "mean_delta_binding_margin")
    erase_delta = _float(erase, "mean_delta_binding_margin")
    random_erase_delta = _float(random_erase, "mean_delta_binding_margin")
    source_queried_minus_competitor = _float(source, "mean_selective_queried_delta")
    target_queried_minus_competitor = _float(target, "mean_selective_queried_delta")
    random_queried_minus_competitor = _float(random_steer, "mean_selective_queried_delta")

    changed_argmax = [
        _float(row, "changed_argmax_rate")
        for row in summary
        if row["intervention"] in {"steer_source", "steer_target"}
    ]
    mean_argmax_change = _mean(changed_argmax)
    selectivity = float(probe["test_accuracy_minus_shuffled"])

    random_beats_source = abs(random_steer_delta) >= abs(source_delta)
    steering_mean_abs = (abs(source_delta) + abs(target_delta)) / 2.0
    queried_minus_competitor_abs = (
        abs(source_queried_minus_competitor)
        + abs(target_queried_minus_competitor)
    ) / 2.0
    random_queried_minus_competitor_abs = abs(random_queried_minus_competitor)

    gates = [
        {
            "gate": "probe_selectivity",
            "passed": int(selectivity >= args.min_probe_selectivity),
            "value": selectivity,
            "threshold": f">={args.min_probe_selectivity}",
        },
        {
            "gate": "bidirectional_sign",
            "passed": int(source_delta > 0 and target_delta < 0),
            "value": f"source={source_delta:.6f};target={target_delta:.6f}",
            "threshold": "source>0 and target<0",
        },
        {
            "gate": "steering_magnitude",
            "passed": int(steering_mean_abs >= args.min_mean_abs_steering),
            "value": steering_mean_abs,
            "threshold": f">={args.min_mean_abs_steering}",
        },
        {
            "gate": "random_steering_control",
            "passed": int(not random_beats_source),
            "value": f"source_abs={abs(source_delta):.6f};random_abs={abs(random_steer_delta):.6f}",
            "threshold": "source_abs > random_abs",
        },
        {
            "gate": "queried_logprob_specificity_diagnostic",
            "passed": int(
                queried_minus_competitor_abs >= args.min_selective_abs
                and queried_minus_competitor_abs > random_queried_minus_competitor_abs
            ),
            "value": (
                f"belief_abs={queried_minus_competitor_abs:.6f};"
                f"random_abs={random_queried_minus_competitor_abs:.6f}"
            ),
            "threshold": (
                f"diagnostic only: belief_abs>={args.min_selective_abs} and "
                "belief_abs>random_abs"
            ),
        },
        {
            "gate": "argmax_effect",
            "passed": int(mean_argmax_change >= args.min_argmax_change),
            "value": mean_argmax_change,
            "threshold": f">={args.min_argmax_change}",
        },
        {
            "gate": "erasure_effect",
            "passed": int(
                abs(erase_delta) >= args.min_erasure_abs
                and abs(erase_delta) > abs(random_erase_delta) + args.min_erasure_gap
            ),
            "value": f"belief_abs={abs(erase_delta):.6f};random_abs={abs(random_erase_delta):.6f}",
            "threshold": (
                f"belief_abs>={args.min_erasure_abs} and "
                f"belief_abs>random_abs+{args.min_erasure_gap}"
            ),
        },
    ]

    causal_gates = {
        row["gate"]: bool(row["passed"])
        for row in gates
        if row["gate"]
        in {
            "probe_selectivity",
            "bidirectional_sign",
            "steering_magnitude",
            "random_steering_control",
            "argmax_effect",
            "erasure_effect",
        }
    }
    readout_key = str(probe["readout_key"])
    if readout_key == "final_token":
        positive_name = "typed_final_token_steering_positive"
        sign_only_name = "final_token_sign_only_intervention_needs_random_ensemble"
        negative_name = "final_token_probe_positive_intervention_negative"
    elif readout_key == "query_binding":
        positive_name = "typed_query_binding_steering_positive"
        sign_only_name = "query_binding_readable_sign_only_intervention_weak"
        negative_name = "query_binding_readable_intervention_negative"
    else:
        positive_name = f"typed_{readout_key}_steering_positive"
        sign_only_name = f"{readout_key}_sign_only_intervention_weak"
        negative_name = f"{readout_key}_probe_positive_intervention_negative"

    if all(causal_gates.values()):
        decision = positive_name
        paper_action = "main_text_causal_channel_candidate"
    elif gates[0]["passed"] and gates[1]["passed"]:
        decision = sign_only_name
        paper_action = "appendix_or_boundary_evidence"
    elif gates[0]["passed"]:
        decision = negative_name
        paper_action = "main_text_boundary_if_framed_as_causal_inertness"
    else:
        decision = "probe_and_intervention_negative"
        paper_action = "do_not_use_for_mechanism_claim"

    return {
        "decision": decision,
        "paper_action": paper_action,
        "readout_key": probe["readout_key"],
        "layer": probe["layer"],
        "model": probe["model"],
        "n_train": probe["n_train"],
        "n_test": probe["n_test"],
        "n_hard": probe["n_hard"],
        "probe_selectivity": selectivity,
        "probe_test_accuracy": probe["probe"]["test_accuracy"],
        "shuffled_test_accuracy": probe["shuffled_label_control"]["test_accuracy"],
        "source_delta_binding_margin": source_delta,
        "target_delta_binding_margin": target_delta,
        "random_steer_delta_binding_margin": random_steer_delta,
        "erase_delta_binding_margin": erase_delta,
        "random_erase_delta_binding_margin": random_erase_delta,
        "source_queried_minus_max_mean_competitor_delta": source_queried_minus_competitor,
        "target_queried_minus_max_mean_competitor_delta": target_queried_minus_competitor,
        "random_queried_minus_max_mean_competitor_delta": random_queried_minus_competitor,
        "source_selective_queried_delta": source_queried_minus_competitor,
        "target_selective_queried_delta": target_queried_minus_competitor,
        "random_selective_queried_delta": random_queried_minus_competitor,
        "mean_argmax_change": mean_argmax_change,
        "gates": gates,
    }


def _write_report(
    path: Path,
    decision: dict[str, Any],
    overview: list[dict[str, str]],
    summary_digest: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    readout_key = str(decision["readout_key"])
    if readout_key == "final_token":
        site_phrase = "late answer-state readout"
        allowed_site = "late answer-state"
        next_gate = (
            "Run a random-direction ensemble and alpha sweep at `final_token`. "
            "A main causal claim requires the belief direction to produce "
            "label-aligned bidirectional effects beyond the random-direction "
            "distribution, not merely large perturbations of the final state."
        )
    elif readout_key == "query_binding":
        site_phrase = "query-local binding readout"
        allowed_site = "query-local binding site"
        next_gate = (
            "Run the same typed direction intervention at the `final_token` "
            "answer-state readout. If final-token intervention is strong while "
            "query-binding intervention remains weak, the main mechanism object "
            "should become late answer-state arbitration over a readable but "
            "causally inert query-belief channel."
        )
    else:
        site_phrase = f"`{readout_key}` readout"
        allowed_site = f"`{readout_key}` readout"
        next_gate = (
            "Run matched random-direction and alpha-sweep controls before "
            "promoting this readout into a causal mechanism claim."
        )

    run_label = "full object-decoy run" if int(decision["n_hard"]) >= 200 else "screening run"
    lines = [
        "# Stage-5 Typed Direction Intervention Report",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Paper action: `{decision['paper_action']}`",
        f"- Source run: `{args.run_dir}`",
        f"- Model: `{decision['model']}`",
        f"- Readout key: `{decision['readout_key']}`",
        f"- Layer: `{decision['layer']}`",
        f"- Hard rows: `{decision['n_hard']}`",
        "",
        "## Headline",
        "",
        (
            "The belief variable remains selectively probe-readable at the "
            f"{site_phrase}, but typed hidden-state intervention does not yet "
            f"support a strong causal channel claim. The {run_label} shows "
            "sign-consistent binding-margin steering, weak erasure, low argmax "
            "impact, and insufficient random-direction evidence for a main "
            "causal claim."
        ),
        "",
        "## Key Numbers",
        "",
        "| measure | value |",
        "| --- | ---: |",
        f"| probe_test_accuracy | {float(decision['probe_test_accuracy']):.4f} |",
        f"| shuffled_test_accuracy | {float(decision['shuffled_test_accuracy']):.4f} |",
        f"| probe_selectivity | {float(decision['probe_selectivity']):.4f} |",
        f"| steer_source_delta_binding | {float(decision['source_delta_binding_margin']):.4f} |",
        f"| steer_target_delta_binding | {float(decision['target_delta_binding_margin']):.4f} |",
        f"| steer_random_delta_binding | {float(decision['random_steer_delta_binding_margin']):.4f} |",
        f"| erase_belief_delta_binding | {float(decision['erase_delta_binding_margin']):.4f} |",
        f"| erase_random_delta_binding | {float(decision['random_erase_delta_binding_margin']):.4f} |",
        f"| mean_argmax_change | {float(decision['mean_argmax_change']):.4f} |",
        "",
        "## Gates",
        "",
        "| gate | passed | value | threshold |",
        "| --- | ---: | --- | --- |",
    ]
    for gate in decision["gates"]:
        value = gate["value"]
        if isinstance(value, float):
            value = f"{value:.6f}"
        lines.append(f"| {gate['gate']} | {gate['passed']} | {value} | {gate['threshold']} |")

    lines.extend(
        [
            "",
            "## Intervention Overview",
            "",
            "| intervention | mean delta binding | mean queried lp delta | max mean competitor delta | queried-minus-max-mean competitor |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in overview:
        lines.append(
            f"| {row['intervention']} | "
            f"{_float(row, 'mean_delta_binding_margin'):.4f} | "
            f"{_float(row, 'mean_delta_queried_belief_logprob'):.4f} | "
            f"{_float(row, 'mean_max_competitor_delta_logprob'):.4f} | "
            f"{_float(row, 'mean_selective_queried_delta'):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Cell Digest",
            "",
            "| info | length | intervention | n | delta binding | argmax change |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in summary_digest:
        lines.append(
            f"| {row['info_level']} | {row['context_target_tokens']} | "
            f"{row['intervention']} | {row['n']} | "
            f"{row['mean_delta_binding_margin']:.4f} | "
            f"{row['changed_argmax_rate']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Paper Boundary",
            "",
            "Allowed wording:",
            "",
            "```text",
            (
                f"The queried-belief variable is selectively readable at the "
                f"{allowed_site}, but direct typed interventions at that site "
                "are not yet selective enough to support a strong causal channel "
                "claim. This supports a readable-but-not-yet-causal belief-channel "
                "boundary rather than a representation-protection claim."
            ),
            "```",
            "",
            "Forbidden wording:",
            "",
            "```text",
            "Task descriptions causally protect a portable belief representation.",
            "```",
            "",
            "Next gate:",
            "",
            next_gate,
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Stage-5 typed direction intervention outputs."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-probe-selectivity", type=float, default=0.25)
    parser.add_argument("--min-mean-abs-steering", type=float, default=0.02)
    parser.add_argument("--min-selective-abs", type=float, default=0.02)
    parser.add_argument("--min-argmax-change", type=float, default=0.05)
    parser.add_argument("--min-erasure-abs", type=float, default=0.05)
    parser.add_argument("--min-erasure-gap", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    probe = _read_json(run_dir / "query_binding_probe_direction_metrics.json")
    overview = _read_csv(run_dir / "query_binding_steering_overview.csv")
    summary = _read_csv(run_dir / "query_binding_steering_summary.csv")
    digest = _summarize_effects(summary)
    decision = _compute_decision(probe, overview, summary, args)

    _write_json(output_dir / "stage5_typed_steering_decision.json", decision)
    _write_csv(output_dir / "stage5_typed_steering_gates.csv", decision["gates"])
    _write_csv(output_dir / "stage5_typed_steering_cell_digest.csv", digest)
    _write_csv(output_dir / "stage5_typed_steering_overview.csv", overview)
    _write_report(
        output_dir / "stage5_typed_steering_report.md",
        decision,
        overview,
        digest,
        args,
    )
    print(f"wrote Stage-5 typed steering analysis to {output_dir}")


if __name__ == "__main__":
    main()
