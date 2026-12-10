#!/usr/bin/env python3
"""Validate the R1 wording inventory (no model, no tokenizer).

Checks, for ``acl2027_workspace/r1_wording_inventory_20261123.json``:

* variant 0 of every construction is the current production text, found by
  rendering the Experiment A and B builders with placeholder values;
* every variant uses exactly the placeholders of variant 0, once each, and
  keeps the candidate and rule placeholders in variant-0 order;
* no variant contains a newline or ``|``; variants of one construction are
  distinct;
* each construction has 12 variants, enough for a 4/4/4 split.

It does not judge meaning. That is the human equivalence check.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import build_acl2027_behavioral_mainline_banks as A  # noqa: E402
from scripts import build_acl2027_behavioral_mainline_experiment_b as B  # noqa: E402

INVENTORY = REPO / "acl2027_workspace/r1_wording_inventory_20261123.json"
VARIANTS_PER_CONSTRUCTION = 12
ORDERED = ("{QB}", "{RE}", "{OA}", "{OD}", "{X}", "{Y}", "{Z}")
PLACEHOLDER = re.compile(r"\{[A-Za-z]+\}")


def placeholder_world(topology: str) -> dict[str, Any]:
    return {"world_id": "PLACEHOLDER", "topology": topology, "queried_agent": "{q}", "other_agent": "{o}",
            "moving_agent": "{m}", "target_object": "{x}",
            "candidate_answers": {"queried_belief": "{QB}", "reality": "{RE}", "other_agent": "{OA}",
                                  "object_distractor": "{OD}"}}


def production_text() -> str:
    """Everything the builders render for placeholder worlds of all four topologies."""
    A.FIELD_LABEL_MAP.clear()
    parts = [A.TASK_LINE]
    for topo in ("reality_only", "other_agent", "object", "other_agent_plus_object"):
        w = placeholder_world(topo)
        parts.append(A.question(w))
        for rep in A.FITTING_REPRESENTATIONS:  # R1 varies natural-language wording; symbolic has none
            parts += A.record_lines(w, rep, "target_first")
            parts.append(B.record(w, ["queried_belief", "reality", "other_agent", B.DISTRACTOR], rep))
    parts.append(B.rule_text(("queried_belief", "reality", "other_agent")).replace(
        B.RULE_LABELS["queried_belief"], "{X}").replace(B.RULE_LABELS["reality"], "{Y}").replace(
        B.RULE_LABELS["other_agent"], "{Z}"))
    return "\n".join(parts)


def validate(inventory: dict[str, Any]) -> dict[str, Any]:
    prod = production_text()
    problems: dict[str, list[str]] = {}
    for name, con in inventory["constructions"].items():
        f: list[str] = []
        vs = con["variants"]
        if len(vs) != VARIANTS_PER_CONSTRUCTION:
            f.append(f"{len(vs)} variants, need {VARIANTS_PER_CONSTRUCTION}")
        if len(set(vs)) != len(vs):
            f.append("duplicate variants")
        base = vs[0]
        if base not in prod:
            f.append(f"variant 0 is not production text: {base!r}")
        base_ph = PLACEHOLDER.findall(base)
        base_order = [p for p in base_ph if p in ORDERED]
        for i, v in enumerate(vs):
            ph = PLACEHOLDER.findall(v)
            if sorted(ph) != sorted(base_ph):
                f.append(f"v{i}: placeholders {ph} != {base_ph}")
            elif [p for p in ph if p in ORDERED] != base_order:
                f.append(f"v{i}: candidate/rule placeholder order changed")
            if "\n" in v or "|" in v:
                f.append(f"v{i}: contains newline or '|'")
        if f:
            problems[name] = f
    return {"constructions": len(inventory["constructions"]),
            "variants": sum(len(c["variants"]) for c in inventory["constructions"].values()),
            "problems": problems, "pass": not problems}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    args = parser.parse_args()
    result = validate(json.loads(args.inventory.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
