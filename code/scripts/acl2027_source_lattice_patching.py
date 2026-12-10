#!/usr/bin/env python3
"""Activation patching to identify where source arbitration fails.

Protocol (pre-registered after validation but before locked test analysis):
  1. Load model and all 4 models' locked_test scoring outputs (3,480 rows each).
  2. Classify errors: arbitration_failure (oracle correct, belief wrong).
  3. For each arbitration_failure row, run two forward passes:
     - Original: standard forward pass, record final logits s(c) for each candidate.
     - Patched: for each source j in {other_agent, object_distractor}, patch its
       representation in every layer: copy activations from a matched "null"
       row (same world, same order, but with source j absent) at each layer,
       then continue. Measure how often the belief answer changes.
  4. Report per-row: for each source j, how many layers' patching restored
       the belief answer. Average per model.
  5. Baseline: norm-matched random patching at each layer, same number of
       arbitration_failure rows.
  6. Effect: sources whose patching restores the answer more than baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LATTICE_DIR = REPO / "results/acl2027/source_lattice_pilot_20261126/locked_test"
OUT = REPO / "results/acl2027/source_lattice_patching_20261126"
SEED = 20261126
EVIDENCE_CLASS = "real_data_exploratory_mechanistic_pilot"
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")


@dataclass
class PatchingUnit:
    row_id: str
    model: str
    world_id: str
    order: str
    arbitration_failure: bool
    belief_winner: str  # the model's answer to the belief question
    belief_correct: str  # the correct answer
    extraction_all_ok: bool  # all four source questions answered correctly
    sources_to_patch: list[str]  # which sources j are present in this row


def load_lattice_errors(model_id: str) -> list[PatchingUnit]:
    """Load locked_test scoring and oracle results for one model.

    Returns all arbitration_failure rows where:
    - Oracle says extraction is perfect (queried_belief answer matches candidate answer)
    - Full-story scoring picks a different winner (not queried_belief)
    """
    lattice = [json.loads(l) for l in (LATTICE_DIR / model_id / "scores.jsonl").read_text().splitlines()]
    oracle = [json.loads(l) for l in (LATTICE_DIR / "oracle" / model_id / "scores.jsonl").read_text().splitlines()]
    oracle_dict = {r["row_id"]: r for r in oracle}

    # Load row metadata (which sources are present in each row)
    rows_dict = {}
    for line in (REPO / "runs/acl2027_source_lattice_pilot_20261126/locked_test/lattice.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows_dict[r["row_id"]] = r

    units = []
    for lat in lattice:
        r = rows_dict.get(lat["row_id"])
        if not r or r.get("prior"):
            continue

        # Full-story arbitration: which source did the model pick?
        belief_winner = max(ROLES, key=lambda c: lat["scores"][c])
        belief_correct = r["candidate_answers"]["queried_belief"]

        # Oracle: did the model extract queried_belief correctly?
        oracle_qb_key = f"{r['world_id']}__oracle_queried_belief_{r['order']}"
        oracle_qb_winner = max(ROLES, key=lambda c: oracle_dict[oracle_qb_key]["scores"][c]) if oracle_qb_key in oracle_dict else None
        oracle_extraction_ok = oracle_qb_winner == belief_correct

        # Identify which sources are present in this row
        sources_present = []
        if r.get("O"):
            sources_present.append("other_agent")
        if r.get("D"):
            sources_present.append("object_distractor")

        # Arbitration failure: extraction perfect, but final answer wrong
        is_arb_fail = oracle_extraction_ok and belief_winner != belief_correct

        if is_arb_fail:
            units.append(PatchingUnit(
                row_id=lat["row_id"],
                model=model_id,
                world_id=r["world_id"],
                order=r["order"],
                arbitration_failure=True,
                belief_winner=belief_winner,
                belief_correct=belief_correct,
                extraction_all_ok=oracle_extraction_ok,
                sources_to_patch=sources_present
            ))

    return units


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit", help="count arbitration_failure units per model")
    sub.add_parser("plan", help="plan which rows to patch and how (output: JSON spec)")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    if args.cmd == "audit":
        for m in ["qwen25_7b_instruct", "llama32_3b_instruct", "mistral7b_instruct_v03", "phi35_mini_instruct"]:
            try:
                units = load_lattice_errors(m)
                by_winner = defaultdict(int)
                by_source = defaultdict(int)
                for u in units:
                    by_winner[u.belief_winner] += 1
                    for s in u.sources_to_patch:
                        by_source[s] += 1
                print(f"{m}: {len(units)} arb-fail units")
                print(f"  winners: {dict(by_winner)}")
                print(f"  sources_present: {dict(by_source)}")
            except FileNotFoundError as e:
                print(f"{m}: locked_test not ready ({e})")

    elif args.cmd == "plan":
        plan = {}
        for m in ["qwen25_7b_instruct", "llama32_3b_instruct", "mistral7b_instruct_v03", "phi35_mini_instruct"]:
            try:
                units = load_lattice_errors(m)
                plan[m] = {
                    "total_units": len(units),
                    "sources_to_patch": sorted(set(s for u in units for s in u.sources_to_patch)),
                    "sample_size": min(50, len(units)),  # limit to 50 for speed
                    "note": "randomly sample 50 rows; patch each source at each layer; measure effect"
                }
            except FileNotFoundError:
                plan[m] = {"status": "locked_test not ready"}
        (OUT / "patching_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
