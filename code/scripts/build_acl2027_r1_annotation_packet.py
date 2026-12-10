#!/usr/bin/env python3
"""Build the R1 human equivalence-check packet and score completed annotations.

``build`` writes, under ``--out-dir``:

* ``split_assignment.json``: the seeded 4/4/4 partition of variants 1..11 plus
  variant 0 into discovery/validation/locked_test, fixed before annotation so
  that approval cannot steer which variants land in which split;
* ``annotator_A.csv`` and ``annotator_B.csv``: the same items in two different
  seeded orders, so annotators work independently. Each row shows the
  production sentence and one variant, both filled with a real discovery world;
* ``instructions.md``.

``score`` reads the two completed CSVs plus an optional adjudication CSV and
writes ``approval.json``: Cohen's kappa, items needing adjudication, and the
approved variants per construction and split. A variant is approved only if
both annotators answer ``yes``, or the adjudicator answers ``yes`` on a
disagreement. Variant 0 is the production text and needs no approval.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
INVENTORY = REPO / "acl2027_workspace/r1_wording_inventory_20261123.json"
WORLDS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
SEED = 20261123
SPLITS = ("discovery", "validation", "locked_test")
EXAMPLE_WORLD = "ACL27-D-004"  # other_agent_plus_object: every placeholder is meaningful
RULE_EXAMPLE = {"{X}": "current actual location", "{Y}": "location the queried person personally observed",
                "{Z}": "location reported to the other person"}
ANSWERS = ("yes", "no", "unsure")
FIELDS = ["item_id", "construction", "where_it_appears", "original", "variant", "same_meaning", "comment"]


def fill(text: str, w: dict[str, Any]) -> str:
    c = w["candidate_answers"]
    values = {"{q}": w["queried_agent"], "{o}": w["other_agent"], "{m}": w["moving_agent"],
              "{x}": w["target_object"], "{QB}": c["queried_belief"], "{RE}": c["reality"],
              "{OA}": c["other_agent"], "{OD}": c["object_distractor"], **RULE_EXAMPLE}
    for k, v in values.items():
        text = text.replace(k, v)
    return text


def item_id(construction: str, index: int) -> str:
    return f"{construction}__v{index:02d}"


def split_assignment(inventory: dict[str, Any]) -> dict[str, dict[str, list[int]]]:
    out = {}
    for name, con in sorted(inventory["constructions"].items()):
        idx = list(range(len(con["variants"])))
        rng = random.Random(f"{SEED}|split|{name}")
        rng.shuffle(idx)
        per = len(idx) // len(SPLITS)
        out[name] = {s: sorted(idx[i * per:(i + 1) * per]) for i, s in enumerate(SPLITS)}
    return out


def build(out_dir: Path) -> dict[str, Any]:
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    world = next(json.loads(line) for line in WORLDS.read_text().splitlines()
                 if json.loads(line)["world_id"] == EXAMPLE_WORLD)
    items = []
    for name, con in sorted(inventory["constructions"].items()):
        original = fill(con["variants"][0], world)
        for i, v in enumerate(con["variants"][1:], start=1):
            items.append({"item_id": item_id(name, i), "construction": name, "where_it_appears": con["context"],
                          "original": original, "variant": fill(v, world), "same_meaning": "", "comment": ""})
    out_dir.mkdir(parents=True, exist_ok=True)
    for who in ("A", "B"):
        order = items[:]
        random.Random(f"{SEED}|order|{who}").shuffle(order)
        with (out_dir / f"annotator_{who}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(order)
    assignment = split_assignment(inventory)
    (out_dir / "split_assignment.json").write_text(json.dumps(
        {"seed": SEED, "inventory_sha256": hashlib.sha256(INVENTORY.read_bytes()).hexdigest(),
         "assignment": assignment}, indent=2) + "\n", encoding="utf-8")
    (out_dir / "instructions.md").write_text(INSTRUCTIONS.format(n=len(items), world=EXAMPLE_WORLD),
                                             encoding="utf-8")
    return {"items": len(items), "constructions": len(inventory["constructions"]), "out_dir": str(out_dir)}


def read_answers(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = {r["item_id"]: r["same_meaning"].strip().lower() for r in csv.DictReader(f)}
    bad = {k: v for k, v in rows.items() if v not in ANSWERS}
    if bad:
        raise SystemExit(f"{path}: blank or invalid answers for {len(bad)} items, e.g. {sorted(bad)[:3]}")
    return rows


def cohen_kappa(a: dict[str, str], b: dict[str, str]) -> float:
    keys = sorted(a)
    n = len(keys)
    p_o = sum(a[k] == b[k] for k in keys) / n
    p_e = sum((sum(a[k] == c for k in keys) / n) * (sum(b[k] == c for k in keys) / n) for c in ANSWERS)
    return 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)


def score(out_dir: Path, adjudication: Path | None) -> dict[str, Any]:
    a, b = read_answers(out_dir / "annotator_A.csv"), read_answers(out_dir / "annotator_B.csv")
    if set(a) != set(b):
        raise SystemExit("annotator files cover different items")
    disagree = sorted(k for k in a if not (a[k] == b[k] == "yes") and not (a[k] == b[k] == "no"))
    adj = read_answers(adjudication) if adjudication else {}
    missing = [k for k in disagree if k not in adj]
    approved_ids = {k for k in a if a[k] == b[k] == "yes"} | {k for k in disagree if adj.get(k) == "yes"}
    assignment = json.loads((out_dir / "split_assignment.json").read_text())["assignment"]
    approved: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for name, splits in assignment.items():
        for s, idx in splits.items():
            approved[name][s] = [i for i in idx if i == 0 or item_id(name, i) in approved_ids]
    thin = {f"{n}/{s}": len(v) for n, sp in approved.items() for s, v in sp.items() if len(v) < 2}
    result = {"items": len(a), "cohen_kappa": round(cohen_kappa(a, b), 4), "needs_adjudication": disagree,
              "adjudication_missing": missing, "approved": approved,
              "splits_with_fewer_than_two_approved_variants": thin,
              "complete": not missing, "scoring_authorized": False}
    (out_dir / "approval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


INSTRUCTIONS = """# R1 wording check: instructions

You will see {n} pairs. Each pair is an **original** sentence from a
false-belief reasoning task and a reworded **variant**. Both use the same
example names and places (world {world}).

For each pair, fill in `same_meaning` with one word:

- `yes`: a careful reader would draw exactly the same conclusions from the
  variant as from the original. Same people, same object, same places, same
  actions, and the same facts about who saw, heard, or received what. If the
  original says something is *not* a move record or *not* evidence, the
  variant must say so too.
- `no`: any of those facts differ, are added, or are lost, or the variant
  could reasonably be read in a different way.
- `unsure`: you cannot decide. Say why in `comment`.

Judge meaning only. Ignore style. The candidate location phrases are copied
exactly and their order is fixed, so do not comment on them unless they read
wrongly in context.

Work alone. Do not discuss items with the other annotator before both files
are complete. Do not change `item_id` or any other column.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-dir", type=Path, default=REPO / "acl2027_workspace/r1_annotation_packet_20261123")
    s = sub.add_parser("score")
    s.add_argument("--out-dir", type=Path, default=REPO / "acl2027_workspace/r1_annotation_packet_20261123")
    s.add_argument("--adjudication", type=Path)
    args = parser.parse_args()
    result = build(args.out_dir) if args.command == "build" else score(args.out_dir, args.adjudication)
    print(json.dumps({k: v for k, v in result.items() if k != "approved"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
