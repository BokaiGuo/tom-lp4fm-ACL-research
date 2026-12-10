#!/usr/bin/env python3
"""Refresh the ACL-2027 frozen-contract hash chain after a pre-freeze edit.

Order: (1) behavioral-mainline contract and protocol hashes in the evidence
registry; (2) the inference-only design contract via its own builder, which
re-pins the registry hash; (3) every 2026-11-20 contract that pins the design
contract; (4) every contract that pins the scorer contract
(``fresh_joint_scoring_activation_contract_20261120.json``), whose bytes change
in step (3).

Only exact old-hash strings are replaced, and only inside the listed files.
``--check`` reports what would change and writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "acl2027_workspace/evidence_status_20261119.json"
REGISTERED = ("behavioral_mainline_contract_20261122", "behavioral_mainline_protocol_20261122")
DESIGN = REPO / "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json"
SCORER = REPO / "acl2027_workspace/fresh_joint_scoring_activation_contract_20261120.json"
DEPENDENTS = sorted(p for p in (REPO / "acl2027_workspace").glob("*_contract_20261120.json") if p != DESIGN)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_hash(paths: list[Path], old: str, new: str, write: bool) -> list[str]:
    changed = []
    for p in paths:
        text = p.read_text(encoding="utf-8")
        if old in text and old != new:
            changed.append(p.name)
            if write:
                p.write_text(text.replace(old, new), encoding="utf-8")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    write = not args.check
    report: dict[str, object] = {}

    text = REGISTRY.read_text(encoding="utf-8")
    for a in json.loads(text)["artifacts"]:
        if a["id"] in REGISTERED and a.get("sha256"):
            new = sha(REPO / a["path"])
            if new != a["sha256"]:
                report[f"registry:{a['id']}"] = new[:12]
                text = text.replace(a["sha256"], new)
    if write:
        REGISTRY.write_text(text, encoding="utf-8")

    old_design, old_scorer = sha(DESIGN), sha(SCORER)
    builder = [sys.executable, str(REPO / "scripts/build_acl2027_inference_only_design_contract.py")]
    if write:
        subprocess.run(builder, check=True, capture_output=True)
    else:
        check = subprocess.run(builder + ["--check"], capture_output=True, text=True)
        report["design_contract_current"] = '"status": "PASS"' in check.stdout
    new_design = sha(DESIGN)
    report["design_pinned_in"] = replace_hash(DEPENDENTS, old_design, new_design, write)
    new_scorer = sha(SCORER)
    report["scorer_pinned_in"] = replace_hash(DEPENDENTS, old_scorer, new_scorer, write)
    report["design_sha256"] = new_design[:12]
    report["scorer_sha256"] = new_scorer[:12]
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
