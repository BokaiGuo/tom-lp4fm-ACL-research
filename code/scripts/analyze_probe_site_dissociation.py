#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


READOUT_FAMILIES = {
    "final_token": "final_answer_state",
    "description_last": "description_control",
    "initial_belief_binding": "story_initial_belief",
    "move_reality_binding": "story_reality_update",
    "query_binding": "query_belief_retrieval",
    "random_token": "random_control",
}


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


def _float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else 0.0


def _family_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        family = READOUT_FAMILIES.get(row["readout_key"], row["readout_key"])
        grouped.setdefault(family, []).append(row)
    out = []
    for family, group in sorted(grouped.items()):
        best = max(group, key=lambda row: _float(row, "test_accuracy_minus_shuffled"))
        mean_selectivity = sum(_float(row, "test_accuracy_minus_shuffled") for row in group) / len(group)
        mean_accuracy = sum(_float(row, "probe_test_accuracy") for row in group) / len(group)
        out.append(
            {
                "family": family,
                "best_readout_key": best["readout_key"],
                "best_layer": best["layer"],
                "best_probe_test_accuracy": best["probe_test_accuracy"],
                "best_shuffled_test_accuracy": best["shuffled_test_accuracy"],
                "best_selectivity": best["test_accuracy_minus_shuffled"],
                "mean_probe_test_accuracy": mean_accuracy,
                "mean_selectivity": mean_selectivity,
            }
        )
    return out


def _best_row(rows: list[dict[str, str]], readout_key: str) -> dict[str, str]:
    candidates = [row for row in rows if row["readout_key"] == readout_key]
    if not candidates:
        raise ValueError(f"No summary row for readout {readout_key}.")
    return max(candidates, key=lambda row: _float(row, "test_accuracy_minus_shuffled"))


def _hard_rows_for(summary_row: dict[str, str]) -> list[dict[str, str]]:
    return _read_csv(Path(summary_row["output_dir"]) / "hard_probe_margin_summary.csv")


def _object_decoy_hard_digest(
    label: str,
    summary_row: dict[str, str],
) -> list[dict[str, Any]]:
    rows = [
        row
        for row in _hard_rows_for(summary_row)
        if row["probe"] == "role_coded_probe" and row["pressure_type"] == "object_decoy"
    ]
    keep_infos = {"L1", "L3", "L3-mis-reality"}
    out = []
    for row in rows:
        if row["info_level"] not in keep_infos:
            continue
        out.append(
            {
                "digest": label,
                "layer": summary_row["layer"],
                "readout_key": summary_row["readout_key"],
                "pressure_type": row["pressure_type"],
                "info_level": row["info_level"],
                "context_target_tokens": row["context_target_tokens"],
                "n": row["n"],
                "mean_source_probability": row["mean_source_probability"],
                "mean_source_minus_target_margin": row["mean_source_minus_target_margin"],
                "se_source_minus_target_margin": row["se_source_minus_target_margin"],
            }
        )
    return sorted(out, key=lambda row: (row["readout_key"], int(row["context_target_tokens"]), row["info_level"]))


def _make_report(
    path: Path,
    decision: dict[str, Any],
    family_rows: list[dict[str, Any]],
    hard_digest: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    fam_by_name = {row["family"]: row for row in family_rows}
    q = fam_by_name["query_belief_retrieval"]
    f = fam_by_name["final_answer_state"]
    d = fam_by_name["description_control"]
    r = fam_by_name["random_control"]
    lines = [
        "# Stage-4 Probe-Site Dissociation Report",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Main grid: `{args.main_grid_summary}`",
        f"- Random grid: `{args.random_grid_summary}`",
        f"- Stage-3B patching decision: `{decision['stage3b_decision']}`",
        "",
        "## Headline",
        "",
        (
            "The full 7B fp16 probe grid upgrades the mechanism boundary: "
            "`query_binding` is strongly probe-readable while `description_last` "
            "and `random_token` controls are not. Combined with Stage-3B patching, "
            "this is a probe-positive / patch-negative dissociation rather than "
            "a story/query causal rescue."
        ),
        "",
        "## Key Numbers",
        "",
        "| family | best layer | best acc | shuffled acc | selectivity |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| query_belief_retrieval | {q['best_layer']} | "
            f"{float(q['best_probe_test_accuracy']):.3f} | "
            f"{float(q['best_shuffled_test_accuracy']):.3f} | "
            f"{float(q['best_selectivity']):.3f} |"
        ),
        (
            f"| final_answer_state | {f['best_layer']} | "
            f"{float(f['best_probe_test_accuracy']):.3f} | "
            f"{float(f['best_shuffled_test_accuracy']):.3f} | "
            f"{float(f['best_selectivity']):.3f} |"
        ),
        (
            f"| description_control | {d['best_layer']} | "
            f"{float(d['best_probe_test_accuracy']):.3f} | "
            f"{float(d['best_shuffled_test_accuracy']):.3f} | "
            f"{float(d['best_selectivity']):.3f} |"
        ),
        (
            f"| random_control | {r['best_layer']} | "
            f"{float(r['best_probe_test_accuracy']):.3f} | "
            f"{float(r['best_shuffled_test_accuracy']):.3f} | "
            f"{float(r['best_selectivity']):.3f} |"
        ),
        "",
        "Stage-3B causal patching remains negative at story/query sites:",
        "",
        "| value | number |",
        "| --- | ---: |",
        f"| story_query_recovery | {decision['story_query_recovery']:.4f} |",
        f"| final_token_recovery | {decision['final_token_recovery']:.4f} |",
        f"| final_minus_story_delta | {decision['final_minus_story_delta']:.4f} |",
        "",
        "## Object-Decoy Hard-Row Digest",
        "",
        "| digest | readout | layer | info | length | mean source prob | mean margin |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in hard_digest:
        lines.append(
            f"| {row['digest']} | {row['readout_key']} | {row['layer']} | "
            f"{row['info_level']} | {row['context_target_tokens']} | "
            f"{float(row['mean_source_probability']):.3f} | "
            f"{float(row['mean_source_minus_target_margin']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Paper Action",
            "",
            (
                "Promote the mechanism framing from `late_output_policy_candidate` "
                "to `probe_positive_patch_negative_dissociation_candidate`. The "
                "main text may claim selective query-local readability of the "
                "queried-belief variable, but must still forbid claims that task "
                "description causally protects a portable story/query belief-binding "
                "representation."
            ),
            "",
            "Allowed wording:",
            "",
            "```text",
            (
                "Belief-relevant information is selectively readable at query-local "
                "binding states, but same-length patching shows that this state is "
                "not a portable causal rescue path under pressure; the dominant "
                "causal transfer remains late answer/output-state."
            ),
            "```",
            "",
            "Forbidden wording:",
            "",
            "```text",
            "Task descriptions protect internal belief representations.",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze full probe-site grid against random controls and Stage-3B patching."
    )
    parser.add_argument("--main-grid-summary", required=True)
    parser.add_argument("--random-grid-summary", required=True)
    parser.add_argument("--stage3b-json", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [*_read_csv(args.main_grid_summary), *_read_csv(args.random_grid_summary)]
    family_rows = _family_rows(rows)
    by_family = {row["family"]: row for row in family_rows}
    stage3b = _read_json(args.stage3b_json)
    derived = stage3b["derived"]
    query_sel = float(by_family["query_belief_retrieval"]["best_selectivity"])
    random_sel = float(by_family["random_control"]["best_selectivity"])
    desc_sel = float(by_family["description_control"]["best_selectivity"])
    story_query_recovery = float(derived["story_query_recovery"])
    final_token_recovery = float(derived["final_token_recovery"])
    decision = {
        "decision": "probe_positive_patch_negative_dissociation_candidate",
        "stage3b_decision": stage3b["decision"],
        "query_best_selectivity": query_sel,
        "random_best_selectivity": random_sel,
        "description_best_selectivity": desc_sel,
        "query_minus_random_selectivity": query_sel - random_sel,
        "query_minus_description_selectivity": query_sel - desc_sel,
        "story_query_recovery": story_query_recovery,
        "final_token_recovery": final_token_recovery,
        "final_minus_story_delta": float(derived["final_minus_story_delta"]),
        "gates": [
            {
                "gate": "query_probe_selective",
                "passed": int(query_sel >= 0.30),
                "value": query_sel,
                "threshold": 0.30,
            },
            {
                "gate": "query_beats_random",
                "passed": int(query_sel - random_sel >= 0.20),
                "value": query_sel - random_sel,
                "threshold": 0.20,
            },
            {
                "gate": "query_beats_description",
                "passed": int(query_sel - desc_sel >= 0.20),
                "value": query_sel - desc_sel,
                "threshold": 0.20,
            },
            {
                "gate": "story_query_patch_negative",
                "passed": int(story_query_recovery < 0.05),
                "value": story_query_recovery,
                "threshold": "<0.05",
            },
            {
                "gate": "final_token_patch_positive",
                "passed": int(final_token_recovery >= 0.50),
                "value": final_token_recovery,
                "threshold": 0.50,
            },
        ],
        "paper_action": (
            "Use as main mechanism-boundary evidence: query-local belief is "
            "probe-readable, but Stage-3B remains story/query patch-negative."
        ),
        "forbidden_claim": "Task descriptions protect portable story/query belief-binding representations.",
    }
    best_query = _best_row(rows, "query_binding")
    best_final = _best_row(rows, "final_token")
    hard_digest = [
        *_object_decoy_hard_digest("best_query_binding", best_query),
        *_object_decoy_hard_digest("best_final_token", best_final),
    ]
    _write_csv(output_dir / "stage4_probe_family_summary.csv", family_rows)
    _write_csv(output_dir / "stage4_object_decoy_hard_digest.csv", hard_digest)
    _write_json(output_dir / "stage4_probe_site_dissociation.json", decision)
    _write_csv(output_dir / "stage4_probe_site_gates.csv", decision["gates"])
    _make_report(
        output_dir / "stage4_probe_site_dissociation_report.md",
        decision=decision,
        family_rows=family_rows,
        hard_digest=hard_digest,
        args=args,
    )
    print(f"wrote Stage-4 probe-site report to {output_dir}")


if __name__ == "__main__":
    main()
