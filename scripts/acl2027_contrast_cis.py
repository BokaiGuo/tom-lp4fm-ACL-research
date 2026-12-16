#!/usr/bin/env python3
"""Error bars for every headline contrast in the ledger.

P14 established that a single lexical choice in the question moves the programme's central contrast
by 0.30 with non-overlapping confidence intervals. Every point estimate in the ledger is therefore one
draw from a distribution over phrasings, and until now none of them carried an interval.

This script computes, for each headline contrast, a paired world-cluster bootstrap interval: the same
world contributes to both sides, so the interval reflects within-world pairing rather than treating
the two cells as independent samples.

It does not run models. It reads the probe and the scores that already exist.

Usage:
  python3 scripts/acl2027_contrast_cis.py report
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
RESAMPLES = 4000
SEED = 20261216

# (label, probe, scores, condition fields, cell A, cell B, metric)
# metric: "accuracy" uses the row's correct_role; "belief" uses queried_belief.
SPECS = [
    ("P3b depth d1m2 -> d3 (belief q)", "runs/acl2027_p3b_exposure_20261212/probe.jsonl",
     "results/acl2027/p3b_exposure_20261212/qwen3_8b_instruct/scores.jsonl",
     ("exposure", "question"), ("d1m2", "belief"), ("d3", "belief"), "belief"),
    ("P6 access isolated", "runs/acl2027_p6_access_20261213/probe.jsonl",
     "results/acl2027/p6_access_20261213/qwen3_8b_instruct/scores.jsonl",
     ("access", "competition"), ("observed", "isolated"), ("not_observed", "isolated"), "accuracy"),
    ("P7 report vs directory (observed)", "runs/acl2027_p7_competitor_20261214/probe.jsonl",
     "results/acl2027/p7_competitor_20261214/qwen3_8b_instruct/scores.jsonl",
     ("access", "competitor"), ("observed", "report"), ("observed", "directory"), "accuracy"),
    ("P10 L4 vs L0 (not_observed)", "runs/acl2027_p10_length_slope_20261215/probe.jsonl",
     "results/acl2027/p10_length_slope_20261215/qwen3_8b_instruct/scores.jsonl",
     ("access", "level"), ("not_observed", 4), ("not_observed", 0), "belief"),
    ("P11 eventive vs none (not_observed)", "runs/acl2027_p11_filler_domain_20261215/probe.jsonl",
     "results/acl2027/p11_filler_domain_20261215/qwen3_8b_instruct/scores.jsonl",
     ("access", "filler"), ("not_observed", "doc"), ("not_observed", "none"), "belief"),
    ("P12 access (dialogue, clean cell)",
     "runs/acl2027_p12_dialogue_sentiment_20261215/probe.jsonl",
     "results/acl2027/p12_dialogue_sentiment_v2_20261215/qwen3_8b_instruct/scores.jsonl",
     ("access", "competitor", "filler"),
     ("observed", "none", "none"), ("not_observed", "none", "none"), "accuracy"),
    ("P2 crt vs cf_random", "runs/acl2027_p2_demonstrations_20261211/probe.jsonl",
     "results/acl2027/p2_demonstrations_v2_20261212/qwen3_8b_instruct/scores.jsonl",
     ("arm",), ("crt",), ("cf_random",), "belief"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def cell_key(row: Mapping[str, Any], fields: Sequence[str]) -> tuple:
    return tuple(row[f] for f in fields)


def unit_id(row: Mapping[str, Any]) -> str:
    """The unit a bootstrap resamples over: a world in the spatial probes, a dialogue in P12."""
    return row.get("world_id") or row["dialogue_id"]


def outcome(row: Mapping[str, Any], scores: Mapping[str, float], metric: str) -> int:
    win = max(ROLES, key=lambda c: scores[c])
    if metric == "accuracy":
        correct = row.get("correct_role") or row.get("correct_role", "queried_belief")
        return int(win == correct)
    return int(win == "queried_belief")


def contrast(spec) -> dict[str, Any]:
    label, probe, scores, fields, a_cell, b_cell, metric = spec
    bank = {r["row_id"]: r for r in read_jsonl(REPO / probe)}
    a: dict[str, int] = {}
    b: dict[str, int] = {}
    for r in read_jsonl(REPO / scores):
        row = bank[r["row_id"]]
        key = cell_key(row, fields)
        if key == a_cell:
            a[unit_id(row)] = outcome(row, r["scores"], metric)
        elif key == b_cell:
            b[unit_id(row)] = outcome(row, r["scores"], metric)
    worlds = sorted(set(a) & set(b))
    if not worlds:
        return {"label": label, "status": "no paired worlds"}
    diffs = [b[w] - a[w] for w in worlds]
    point = sum(diffs) / len(diffs)
    rng = random.Random(SEED)
    boots = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(RESAMPLES))
    return {"label": label, "n_pairs": len(worlds),
            "a": round(sum(a[w] for w in worlds) / len(worlds), 3),
            "b": round(sum(b[w] for w in worlds) / len(worlds), 3),
            "difference": round(point, 3),
            "ci95": [round(boots[int(0.025 * RESAMPLES)], 3), round(boots[int(0.975 * RESAMPLES)], 3)],
            "excludes_zero": not (boots[int(0.025 * RESAMPLES)] <= 0 <= boots[int(0.975 * RESAMPLES)])}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report")
    args = p.parse_args()
    rows = [contrast(s) for s in SPECS]
    out = {"evidence_class": "real_data_exploratory_pilot", "claim_eligible": False,
           "resamples": RESAMPLES, "contrasts": rows}
    (REPO / "results/acl2027").mkdir(parents=True, exist_ok=True)
    (REPO / "results/acl2027/contrast_cis_20261216.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
