#!/usr/bin/env python3
"""R4 generation sentinel: draw the fixed-seed sample and define the answer parser.

Implements ``measurement_robustness_inference_only.R4_generation_sentinel`` of
``acl2027_workspace/behavioral_mainline_contract_20261122.json``. This script
loads no model and runs no decoding. It writes the sample manifest that a
later, separately authorized generation run must use, plus the parser used to
map generated text to a licensed candidate.

Sample: 10% of rows per (split, cell or bank type, representation), at least
one row per stratum, chosen by a seed fixed before any scoring. The locked-test
part of the sample is recorded but must not be decoded until the locked test is
opened under the protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

BUILD_ID = "acl2027_r4_generation_sentinel_sample_20261122"
SEED = 20261122
FRACTION = 0.10
DECODING = {"strategy": "greedy", "temperature": 0.0, "max_new_tokens": 16, "prompt": "identical to scoring prompt"}
AGREEMENT_THRESHOLD = 0.80
UNPARSEABLE = "UNPARSEABLE"
LOCKED_SPLIT = "locked_test"
KNOWN_SPLITS = ("discovery", "validation", LOCKED_SPLIT)


def parse_generation(text: str, candidate_answers: Mapping[str, str], licensed_roles: Sequence[str]) -> str:
    """Return the role whose candidate string occurs first in ``text``; UNPARSEABLE otherwise.

    Matching is case-insensitive on whole candidate strings. A candidate that is
    not licensed for the row, or no candidate at all, gives UNPARSEABLE. Ties on
    the start offset (impossible when candidates are not substrings of each
    other) also give UNPARSEABLE.
    """
    low = text.lower()
    hits = []
    for role, s in candidate_answers.items():
        i = low.find(s.lower())
        if i >= 0:
            hits.append((i, role))
    if not hits:
        return UNPARSEABLE
    hits.sort()
    if len(hits) > 1 and hits[0][0] == hits[1][0]:
        return UNPARSEABLE
    role = hits[0][1]
    return role if role in licensed_roles else UNPARSEABLE


def stratum(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (row["split"], str(row.get("cell") or row.get("bank_type")), row["representation"])


def draw(rows: Sequence[Mapping[str, Any]], experiment: str, seed: int = SEED,
         fraction: float = FRACTION) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for r in rows:
        if r["split"] not in KNOWN_SPLITS:
            raise ValueError(f"unknown split {r['split']!r}; refusing to guess whether it is locked")
        groups[stratum(r)].append(r["row_id"])
    picked = []
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng = random.Random(f"{seed}|{experiment}|{'|'.join(key)}")
        n = max(1, math.ceil(fraction * len(ids)))
        for rid in sorted(rng.sample(ids, n)):
            picked.append({"experiment": experiment, "row_id": rid, "split": key[0], "stratum": key[1],
                           "representation": key[2], "decode_now": key[0] != LOCKED_SPLIT})
    return picked


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--bank", action="append", nargs=2, metavar=("EXPERIMENT", "JSONL"),
                        help="experiment label and bank path; repeatable")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/acl2027_r4_generation_sentinel_draft_20261122"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    banks = args.bank or [
        ["A", "runs/acl2027_behavioral_mainline_banks_draft_20261122/experiment_a_banks.jsonl"],
        ["B", "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122/experiment_b_banks.jsonl"],
    ]
    sample, inputs = [], {}
    for exp, path in banks:
        p = repo / path
        sample += draw(read_jsonl(p), exp)
        inputs[exp] = {"path": path, "sha256": sha256(p)}
    out = repo / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sample), encoding="utf-8")
    manifest = {
        "build_id": BUILD_ID,
        "scope": "sample_definition_only_no_model_no_decoding",
        "seed": SEED,
        "fraction": FRACTION,
        "decoding": DECODING,
        "parser": "scripts/build_acl2027_r4_generation_sentinel.py:parse_generation",
        "agreement_threshold_with_W": AGREEMENT_THRESHOLD,
        "inputs": inputs,
        "sample_sha256": sha256(out / "sample.jsonl"),
        "rows_by_experiment_and_split": {f"{e}/{s}": n for (e, s), n in
                                         sorted(Counter((x["experiment"], x["split"]) for x in sample).items())},
        "locked_test_rows_not_to_decode_before_opening": sum(1 for x in sample if not x["decode_now"]),
        "scoring_authorized": False,
        "claim_eligible": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("rows_by_experiment_and_split",
                                               "locked_test_rows_not_to_decode_before_opening")}, indent=2))


if __name__ == "__main__":
    main()
