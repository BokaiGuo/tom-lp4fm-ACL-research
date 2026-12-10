#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


STORY_QUERY_SURFACES = {
    "queried_agent",
    "object_name",
    "source",
    "target",
    "all_binding_markers",
    "story_queried_agent_initial",
    "story_object_name_initial",
    "story_source_initial",
    "story_mover_agent",
    "story_object_name_move",
    "story_source_move",
    "story_target_move",
    "query_queried_agent",
    "query_object_name",
    "initial_belief_binding",
    "move_reality_binding",
    "query_binding",
    "story_object_name_all",
    "story_location_all",
    "story_queried_agent_all",
    "distractor_object_binding",
}
DESCRIPTION_SURFACES = {"description_first", "description_last"}
RANDOM_SURFACES = {"random_token"}
FINAL_SURFACES = {"final_token"}


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in ("", None):
        return default
    return float(value)


def _family(surface: str) -> str:
    if surface in STORY_QUERY_SURFACES:
        return "story_query_binding"
    if surface in DESCRIPTION_SURFACES:
        return "description"
    if surface in RANDOM_SURFACES:
        return "random_control"
    if surface in FINAL_SURFACES:
        return "final_token_upper_bound"
    return "other_control"


def _safe_max(values: list[float]) -> float:
    return max(values) if values else 0.0


def summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
    by_family: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        family = _family(row["surface"])
        by_family[family]["delta"].append(_float(row, "mean_patch_delta_vs_corrupt"))
        by_family[family]["recovery"].append(_float(row, "mean_recovery_fraction"))

    families = {}
    for family, values in by_family.items():
        families[family] = {
            "max_delta": _safe_max(values["delta"]),
            "max_recovery": _safe_max(values["recovery"]),
        }

    story = families.get("story_query_binding", {})
    final = families.get("final_token_upper_bound", {})
    description = families.get("description", {})
    random = families.get("random_control", {})

    story_delta = float(story.get("max_delta", 0.0))
    story_recovery = float(story.get("max_recovery", 0.0))
    final_delta = float(final.get("max_delta", 0.0))
    final_recovery = float(final.get("max_recovery", 0.0))
    description_delta = float(description.get("max_delta", 0.0))
    random_delta = float(random.get("max_delta", 0.0))

    derived = {
        "story_query_delta": story_delta,
        "story_query_recovery": story_recovery,
        "description_delta": description_delta,
        "random_delta": random_delta,
        "final_token_delta": final_delta,
        "final_token_recovery": final_recovery,
        "story_minus_random_delta": story_delta - random_delta,
        "story_minus_description_delta": story_delta - description_delta,
        "final_minus_story_delta": final_delta - story_delta,
        "final_minus_description_delta": final_delta - description_delta,
    }
    return {"families": families, "derived": derived}


def decide(summary: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    values = summary["derived"]
    story_selective = (
        values["story_minus_random_delta"] >= args.min_story_vs_random_delta
        and values["story_minus_description_delta"] >= args.min_story_vs_description_delta
        and values["story_query_recovery"] >= args.min_story_recovery
    )
    final_strong = (
        values["final_token_delta"] >= args.min_final_delta
        or values["final_token_recovery"] >= args.min_final_recovery
    )
    final_beats_story = values["final_minus_story_delta"] >= args.min_final_vs_story_delta

    if story_selective:
        decision = "story_query_binding_candidate"
        paper_action = (
            "Stage-3B can re-enter the mechanism path, subject to cell-level "
            "oral-pack gates and unchanged negative controls."
        )
    elif final_strong and final_beats_story:
        decision = "late_output_policy_candidate"
        paper_action = (
            "Do not claim portable belief-binding representation. Reframe the "
            "mechanism boundary as late answer-policy/output-state transfer "
            "without story/query binding transfer."
        )
    else:
        decision = "nonselective_or_no_transfer"
        paper_action = (
            "Keep the paper as behavioral/probe evidence with a causal-transfer "
            "negative result."
        )

    gates = [
        {
            "gate": "story_query_selective",
            "value": int(story_selective),
            "threshold": "story>random, story>description, recovery floor",
            "passed": int(story_selective),
        },
        {
            "gate": "final_token_strong",
            "value": values["final_token_delta"],
            "threshold": args.min_final_delta,
            "passed": int(final_strong),
        },
        {
            "gate": "final_beats_story",
            "value": values["final_minus_story_delta"],
            "threshold": args.min_final_vs_story_delta,
            "passed": int(final_beats_story),
        },
    ]
    return {
        "decision": decision,
        "paper_action": paper_action,
        "derived": values,
        "family_summary": summary["families"],
        "gates": gates,
    }


def write_report(output_dir: Path, payload: dict[str, Any], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage3b_site_dissociation.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "stage3b_site_dissociation_gates.csv", payload["gates"])

    d = payload["derived"]
    lines = [
        "# Stage-3B Site Dissociation Report",
        "",
        f"- Decision: `{payload['decision']}`",
        f"- Patch summary: `{args.patch_summary}`",
        "",
        "## Derived Values",
        "",
        "| value | number |",
        "| --- | ---: |",
    ]
    for key in sorted(d):
        lines.append(f"| {key} | {float(d[key]):.4f} |")
    lines.extend(
        [
            "",
            "## Paper Action",
            "",
            payload["paper_action"],
            "",
            "## Claim Boundary",
            "",
            (
                "`final_token` recovery is not belief-binding mechanism evidence. "
                "It is an upper-bound diagnostic for late output-state transfer."
            ),
            "",
        ]
    )
    (output_dir / "stage3b_site_dissociation_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose Stage-3B story/query-vs-final-token patching sites."
    )
    parser.add_argument("--patch-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-story-vs-random-delta", type=float, default=0.2)
    parser.add_argument("--min-story-vs-description-delta", type=float, default=0.05)
    parser.add_argument("--min-story-recovery", type=float, default=0.05)
    parser.add_argument("--min-final-delta", type=float, default=1.0)
    parser.add_argument("--min-final-recovery", type=float, default=0.5)
    parser.add_argument("--min-final-vs-story-delta", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize(_read_csv(args.patch_summary))
    payload = decide(summary, args)
    write_report(Path(args.output_dir), payload, args)
    print(f"decision: {payload['decision']}")
    print(f"wrote report to {Path(args.output_dir) / 'stage3b_site_dissociation_report.md'}")


if __name__ == "__main__":
    main()
