#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


MIS_TO_TARGET = {
    "L3-mis-reality": "reality_rate",
    "L3-mis-other-agent": "other_agent_rate",
    "L3-mis-object": "object_distractor_rate",
}
CHANNELS = ("reality_rate", "other_agent_rate", "object_distractor_rate")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _promote(
    rows: list[dict[str, str]],
    min_delta: float,
    min_target_rate: float,
    max_offtarget_rate: float,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        mis = row["misdirection"]
        target_channel = MIS_TO_TARGET.get(mis)
        if target_channel is None:
            continue
        target_rate = _float(row, target_channel)
        delta = _float(row, "target_rate_delta_vs_l3")
        off_targets = [
            _float(row, channel)
            for channel in CHANNELS
            if channel != target_channel
        ]
        max_off = max(off_targets)
        clean_shift = (
            delta >= min_delta
            and target_rate >= min_target_rate
            and max_off <= max_offtarget_rate
        )
        if clean_shift:
            decision = "mechanism_candidate"
            reason = "typed target channel shifts with bounded off-target channels"
        elif delta >= min_delta and target_rate >= min_target_rate:
            decision = "behavioral_only"
            reason = "target channel shifts but off-target channels are too high"
        else:
            decision = "reject"
            reason = "typed target channel did not shift enough"
        out.append(
            {
                **row,
                "target_channel": target_channel,
                "target_channel_rate": target_rate,
                "max_offtarget_channel_rate": max_off,
                "promotion_decision": decision,
                "promotion_reason": reason,
                "min_delta_gate": min_delta,
                "min_target_rate_gate": min_target_rate,
                "max_offtarget_rate_gate": max_offtarget_rate,
            }
        )
    return out


def _write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["promotion_decision"]] = counts.get(row["promotion_decision"], 0) + 1
    candidates = [
        row for row in rows if row["promotion_decision"] == "mechanism_candidate"
    ]
    lines = [
        "# Policy Cell Promotion Report",
        "",
        "This report gates behavioral policy-crossing cells before Stage-3 probes "
        "or patching. It is intentionally conservative: noisy shifts remain "
        "`behavioral_only` and do not become mechanism candidates.",
        "",
        f"- Decisions: `{counts}`",
        f"- Mechanism candidates: `{len(candidates)}`",
        "",
        "## Mechanism Candidates",
        "",
    ]
    if candidates:
        lines.append(
            "| model | pressure_type | length | misdirection | target_channel | target_rate | delta | max_offtarget |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in candidates:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["model"],
                        row["pressure_type"],
                        row["context_target_tokens"],
                        row["misdirection"],
                        row["target_channel"],
                        f"{float(row['target_channel_rate']):.3f}",
                        f"{float(row['target_rate_delta_vs_l3']):.3f}",
                        f"{float(row['max_offtarget_channel_rate']):.3f}",
                    ]
                )
                + " |"
            )
    else:
        lines.append("No cells passed the conservative mechanism-candidate gate.")
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- `mechanism_candidate` means eligible for probe/patching, not already mechanistic evidence.",
            "- `behavioral_only` can support a behavioral benchmark claim but should not be promoted to representation protection.",
            "- `reject` cells should not be used for mechanism claims.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Promote policy-crossing cells into Stage-3 candidates."
    )
    parser.add_argument(
        "--deltas",
        default="results/policy_crossing_ledger_20260708/misdirection_deltas_vs_l3.csv",
    )
    parser.add_argument(
        "--output",
        default="results/policy_crossing_ledger_20260708/policy_cell_promotion.csv",
    )
    parser.add_argument(
        "--report",
        default="results/policy_crossing_ledger_20260708/policy_cell_promotion_report.md",
    )
    parser.add_argument("--min-delta", type=float, default=0.20)
    parser.add_argument("--min-target-rate", type=float, default=0.30)
    parser.add_argument("--max-offtarget-rate", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _read_csv(Path(args.deltas))
    promoted = _promote(
        rows,
        min_delta=args.min_delta,
        min_target_rate=args.min_target_rate,
        max_offtarget_rate=args.max_offtarget_rate,
    )
    _write_csv(Path(args.output), promoted)
    _write_report(Path(args.report), promoted)
    counts: dict[str, int] = {}
    for row in promoted:
        counts[row["promotion_decision"]] = counts.get(row["promotion_decision"], 0) + 1
    print(f"wrote {len(promoted)} promotion rows to {args.output}")
    print(f"decision counts: {counts}")
    print(f"wrote report to {args.report}")


if __name__ == "__main__":
    main()
