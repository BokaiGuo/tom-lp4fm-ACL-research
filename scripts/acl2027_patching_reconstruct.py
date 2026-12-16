#!/usr/bin/env python3
"""Reconstruct per-row arbitration failures and plan activation patching.

Since oracle_analysis.json only contains aggregates, we reconstruct from:
  - oracle scores (direct extraction questions)
  - lattice scores (full story)
  - lattice bank (metadata)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
LATTICE_DIR = REPO / "results/acl2027/source_lattice_pilot_20261126"
BANK_DIR = REPO / "runs/acl2027_source_lattice_pilot_20261126"
OUT = REPO / "results/acl2027/activation_patching_20261126"

ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")


def reconstruct_arbitration_failures(model_id: str) -> list[dict[str, Any]]:
    """Reconstruct per-row arbitration failures from raw scores."""

    # Load lattice scores (full story)
    lattice_scores = {}
    path = LATTICE_DIR / model_id / "scores.jsonl"
    for line in path.read_text().splitlines():
        r = json.loads(line)
        lattice_scores[r["row_id"]] = r

    # Load oracle scores (direct extraction questions)
    oracle_scores = {}
    path = LATTICE_DIR / "oracle" / model_id / "scores.jsonl"
    for line in path.read_text().splitlines():
        r = json.loads(line)
        oracle_scores[r["row_id"]] = r

    # Load lattice bank (metadata)
    lattice_bank = {}
    path = BANK_DIR / "lattice.jsonl"
    for line in path.read_text().splitlines():
        r = json.loads(line)
        lattice_bank[r["row_id"]] = r

    failures = []

    for row_id, lat_score in lattice_scores.items():
        if row_id not in lattice_bank:
            continue

        bank_row = lattice_bank[row_id]
        if bank_row.get("prior"):
            continue

        # Extract world_id and order from row_id
        # Format: ACL27-D-001__M1O0D1T0_target_first
        parts = row_id.rsplit("__", 1)
        if len(parts) != 2:
            continue
        world_id = parts[0]
        cell_order = parts[1]  # e.g., M1O0D1T0_target_first

        # Parse order
        if "_target_first" in cell_order:
            order = "target_first"
        elif "_rival_first" in cell_order:
            order = "rival_first"
        else:
            continue

        # Check oracle: did model extract queried_belief correctly?
        oracle_qb_key = f"{world_id}__oracle_queried_belief_{order}"
        if oracle_qb_key not in oracle_scores:
            continue

        oracle_winner = max(ROLES, key=lambda c: oracle_scores[oracle_qb_key]["scores"][c])
        belief_correct = bank_row["candidate_answers"]["queried_belief"]
        oracle_ok = oracle_winner == belief_correct

        # Check arbitration: did model pick the right source on full story?
        belief_winner = max(ROLES, key=lambda c: lat_score["scores"][c])
        belief_winner_score = lat_score["scores"][belief_winner]
        # belief_correct is the location name (e.g., 'plum warehouse'),
        # but scores keys are role names. The correct role is 'queried_belief'
        belief_correct_score = lat_score["scores"]["queried_belief"]

        # Arbitration failure: extraction perfect, arbitration wrong
        if oracle_ok and belief_winner != "queried_belief":
            sources_present = [s for s in "MODT" if bank_row.get(s)]
            sources_absent = [s for s in "MODT" if not bank_row.get(s)]

            failures.append({
                "row_id": row_id,
                "world_id": world_id,
                "order": order,
                "belief_winner": belief_winner,
                "belief_winner_score": belief_winner_score,
                "belief_correct_score": belief_correct_score,
                "belief_correct": belief_correct,
                "sources_present": sources_present,
                "sources_absent": sources_absent,
                "margin": belief_winner_score - belief_correct_score,
            })

    return failures


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit", help="count arbitration failures per model")
    sub.add_parser("plan", help="plan activation patching protocol")
    sub.add_parser("export", help="export per-row failures as JSONL")

    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.cmd == "audit":
        print("\n=== ARBITRATION FAILURE AUDIT (DISCOVERY) ===\n")

        for model_id in [
            "qwen25_7b_instruct",
            "llama32_3b_instruct",
            "mistral7b_instruct_v03",
            "phi35_mini_instruct"
        ]:
            failures = reconstruct_arbitration_failures(model_id)

            if not failures:
                print(f"{model_id}: 0 failures (data loading issue?)")
                continue

            by_winner = defaultdict(int)
            by_margin = defaultdict(int)
            sources_pres = defaultdict(int)

            for f in failures:
                by_winner[f["belief_winner"]] += 1
                margin_bin = f"margin_{int(f['margin'])}"
                by_margin[margin_bin] += 1
                sources_pres[tuple(sorted(f["sources_present"]))] += 1

            print(f"{model_id}:")
            print(f"  Total arbitration failures: {len(failures)}")
            print(f"  Winners (picked instead of queried_belief):")
            for winner, count in sorted(by_winner.items(), key=lambda x: -x[1]):
                print(f"    {winner}: {count}")
            print(f"  Top source combinations:")
            for combo, count in sorted(sources_pres.items(), key=lambda x: -x[1])[:3]:
                print(f"    {combo}: {count}")

    elif args.cmd == "plan":
        print("\n=== ACTIVATION PATCHING PLAN ===\n")

        plan = {}
        for model_id in [
            "qwen25_7b_instruct",
            "llama32_3b_instruct",
            "mistral7b_instruct_v03",
            "phi35_mini_instruct"
        ]:
            failures = reconstruct_arbitration_failures(model_id)

            if not failures:
                plan[model_id] = {"status": "no failures found"}
                continue

            # Sample 20 for patching (balance per-layer cost)
            sample_size = min(20, len(failures))
            sources_to_patch = sorted(set(s for f in failures for s in f["sources_present"]))

            plan[model_id] = {
                "total_failures": len(failures),
                "sample_size": sample_size,
                "sources_to_patch": sources_to_patch,
                "protocol": {
                    "step_1": "For each of 20 sampled arbitration-failure rows",
                    "step_2": "Find null row (same world/order, but source j absent)",
                    "step_3": "For each layer 0-31: replace activations with null row's",
                    "step_4": "Measure: does final answer change?",
                    "result": "Heat map (layer, source) → effect size",
                },
                "expected_patterns": {
                    "early_layers": "Should show low effect (source identity preserved)",
                    "middle_layers": "Should show rising effect (mention stats computed)",
                    "late_layers": "Should show high effect (arbitration happens here)",
                }
            }

        (OUT / "patching_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan, indent=2))
        print(f"\nSaved to {OUT / 'patching_plan.json'}")

    elif args.cmd == "export":
        print("\n=== EXPORTING PER-ROW FAILURES ===\n")

        for model_id in [
            "qwen25_7b_instruct",
            "llama32_3b_instruct",
            "mistral7b_instruct_v03",
            "phi35_mini_instruct"
        ]:
            failures = reconstruct_arbitration_failures(model_id)

            path = OUT / f"{model_id}_failures.jsonl"
            with open(path, "w") as f:
                for failure in failures:
                    f.write(json.dumps(failure) + "\n")

            print(f"{model_id}: {len(failures)} failures → {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
