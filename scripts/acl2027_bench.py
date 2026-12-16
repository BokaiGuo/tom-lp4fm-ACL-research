#!/usr/bin/env python3
"""Benchmark index: classify every prompt set, check it, and show factor coverage.

This is the entry point for treating the prompt sets as one benchmark rather than a set of
one-off probes. It does not run models; it indexes what exists, verifies that each set's
row count matches its manifest, and prints the factor-coverage matrix so gaps are visible.

Usage:
  python3 scripts/acl2027_bench.py index      # write bench/registry.json
  python3 scripts/acl2027_bench.py coverage   # print set x factor matrix and uncovered pairs
  python3 scripts/acl2027_bench.py check      # verify row counts and file presence
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BENCH = REPO / "bench"
REGISTRY = BENCH / "registry.json"

# The taxonomy. Each category answers a different question; a set belongs to exactly one.
CATEGORIES = {
    "arbitration": "does the model weight sources by the licensed relation?",
    "competition": "which candidate wins, and what makes a candidate compete?",
    "instruction": "can an instruction supply the licence mask?",
    "form": "does surface form (voice, syntax, difficulty) change the answer?",
    "composition": "are two binary source relations composed into a third?",
    "cross_task": "does the same heuristic appear outside the social scenario?",
    "mechanism": "which components carry the effect? (interventions)",
}

SETS: list[dict[str, Any]] = [
    {"name": "lattice", "category": "arbitration", "path": "runs/acl2027_source_lattice_pilot_20261126",
     "file": "lattice.jsonl", "manifest": None,
     "factors": ["cell_subset", "order", "prior"],
     "prereg": "docs/research/acl2027_source_lattice_pilot_protocol_20261126.md"},
    {"name": "move_probe", "category": "competition", "path": "runs/acl2027_move_probe_20261127",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["dest_kind", "access"],
     "prereg": "docs/research/acl2027_move_probe_prereg_20261127.md"},
    {"name": "mask_probe", "category": "instruction", "path": "runs/acl2027_mask_probe_20261209",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["task_line", "cell_subset"],
     "prereg": "docs/research/acl2027_mask_probe_prereg_20261209.md"},
    {"name": "mask_direction", "category": "instruction", "path": "runs/acl2027_mask_direction_probe_20261209",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["instruction_polarity", "cell_subset"],
     "prereg": "docs/research/acl2027_mask_direction_prereg_20261209.md"},
    {"name": "noun_overlap", "category": "competition", "path": "runs/acl2027_noun_overlap_probe_20261210",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["candidatehood", "head_noun_overlap", "access"],
     "prereg": "docs/research/acl2027_noun_overlap_prereg_20261210.md"},
    {"name": "candidate_destination", "category": "competition", "path": "runs/acl2027_candidate_destination_probe_20261210",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["dest_role", "access"],
     "prereg": "docs/research/acl2027_candidate_destination_prereg_20261210.md"},
    {"name": "position_role", "category": "competition", "path": "runs/acl2027_position_role_probe_20261211",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["order", "sentence_role", "access"],
     "prereg": "docs/research/acl2027_position_role_prereg_20261211.md"},
    {"name": "voice", "category": "form", "path": "runs/acl2027_voice_probe_20261211",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["voice_P", "voice_M", "cell_subset"],
     "prereg": "docs/research/acl2027_voice_prereg_20261211.md"},
    {"name": "form_dest", "category": "form", "path": "runs/acl2027_form_dest_promptset_20261211",
     "file": "promptset.jsonl", "manifest": "manifest.json",
     "factors": ["syntax_integrity", "voice_M", "dest_role"],
     "prereg": "docs/research/acl2027_form_dest_prereg_20261211.md"},
    {"name": "syntax_semantics", "category": "form", "path": "runs/acl2027_syntax_semantics_promptset_20261211",
     "file": "promptset.jsonl", "manifest": "manifest.json",
     "factors": ["syntax_integrity", "content_presence", "cell_subset"],
     "prereg": "docs/research/acl2027_syntax_semantics_prereg_20261211.md"},
    {"name": "multifactorial", "category": "form", "path": "runs/acl2027_multifactorial_promptset_20261211",
     "file": "promptset.jsonl", "manifest": "manifest.json",
     "factors": ["voice_P", "voice_M", "voice_O", "voice_T", "difficulty", "dest_role",
                 "rivals", "order", "access", "task_line"],
     "prereg": "docs/research/acl2027_multifactorial_prereg_20261211.md"},
    {"name": "mainline_A", "category": "arbitration", "path": "runs/acl2027_behavioral_mainline_banks_draft_20261122",
     "file": "experiment_a_banks.jsonl", "manifest": "renderer_audit.json",
     "factors": ["bank_type", "shots", "position", "representation"],
     "prereg": "docs/research/acl2027_behavioral_mainline_protocol_20261122.md"},
    {"name": "mainline_B", "category": "composition", "path": "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122",
     "file": "experiment_b_banks.jsonl", "manifest": "renderer_audit.json",
     "factors": ["cell", "order", "representation", "rivals"],
     "prereg": "docs/research/acl2027_behavioral_mainline_protocol_20261122.md"},
    {"name": "p0_generation", "category": "arbitration", "path": "results/acl2027/generation_sentinel_20261211",
     "file": "qwen3_8b_instruct/generations.jsonl", "manifest": "qwen3_8b_instruct/run_manifest.json",
     "factors": ["cell_subset", "readout"],
     "prereg": "docs/research/acl2027_program_evolution_20261211.md"},
    {"name": "p0_destination_gen", "category": "competition", "path": "results/acl2027/p0_destination_20261211",
     "file": "qwen3_8b_instruct/generations.jsonl", "manifest": "qwen3_8b_instruct/run_manifest.json",
     "factors": ["dest_role", "readout"],
     "prereg": "docs/research/acl2027_program_evolution_20261211.md"},
    {"name": "p1_aliasing", "category": "arbitration", "path": "runs/acl2027_p1_aliasing_20261211",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["evidence", "event"],
     "prereg": "docs/research/acl2027_p1_aliasing_prereg_20261211.md"},
    {"name": "cross_task", "category": "cross_task", "path": "results/acl2027/crosstask_v2_20261127",
     "file": "icl_scenarios.jsonl", "manifest": None,
     "factors": ["task", "mention", "recency", "correctness"],
     "prereg": "docs/research/acl2027_crosstask_validation_design_weeks56_20261126.md"},
    {"name": "p2_demonstrations", "category": "composition", "path": "runs/acl2027_p2_demonstrations_20261211",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["shots", "cell"],
     "prereg": "docs/research/acl2027_p2_demonstrations_prereg_20261211.md"},
    {"name": "p3_complexity", "category": "composition", "path": "runs/acl2027_p3_complexity_20261212",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["rivals", "position"],
     "prereg": "docs/research/acl2027_p3_complexity_prereg_20261212.md"},
    {"name": "p3b_exposure", "category": "composition", "path": "runs/acl2027_p3b_exposure_20261212",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["candidatehood", "mention"],
     "prereg": "docs/research/acl2027_p3b_exposure_prereg_20261212.md"},
    {"name": "p4_domain_transfer", "category": "cross_task", "path": "runs/acl2027_p4_domain_transfer_20261212",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["task", "prior"],
     "prereg": "docs/research/acl2027_p4_domain_transfer_prereg_20261212.md"},
    {"name": "p5_wording", "category": "form", "path": "runs/acl2027_p5_wording_20261212",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["difficulty", "task_line"],
     "prereg": "docs/research/acl2027_p5_wording_prereg_20261212.md"},
    {"name": "p6_access", "category": "arbitration", "path": "runs/acl2027_p6_access_20261213",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "rivals"],
     "prereg": "docs/research/acl2027_p6_access_prereg_20261213.md"},
    {"name": "p7_competitor", "category": "competition", "path": "runs/acl2027_p7_competitor_20261214",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "candidatehood"],
     "prereg": "docs/research/acl2027_p7_competitor_prereg_20261214.md"},
    {"name": "p8_length", "category": "competition", "path": "runs/acl2027_p8_length_20261214",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "candidatehood", "difficulty"],
     "prereg": "docs/research/acl2027_p8_length_prereg_20261214.md"},
    {"name": "p9_additivity", "category": "competition", "path": "runs/acl2027_p9_additivity_20261215",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "rivals", "candidatehood", "difficulty"],
     "prereg": "docs/research/acl2027_p9_additivity_prereg_20261215.md"},
    {"name": "p10_length_slope", "category": "competition", "path": "runs/acl2027_p10_length_slope_20261215",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "difficulty"],
     "prereg": "docs/research/acl2027_p10_length_slope_prereg_20261215.md"},
    {"name": "p11_filler_domain", "category": "form", "path": "runs/acl2027_p11_filler_domain_20261215",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "difficulty", "content_presence"],
     "prereg": "docs/research/acl2027_p11_filler_domain_prereg_20261215.md"},
    {"name": "p12_dialogue_sentiment", "category": "cross_task", "path": "runs/acl2027_p12_dialogue_sentiment_20261215",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "candidatehood", "difficulty"],
     "prereg": "docs/research/acl2027_p12_dialogue_sentiment_prereg_20261215.md"},
    {"name": "p13_phrasing_access", "category": "form", "path": "runs/acl2027_p13_phrasing_access_20261215",
     "file": "probe.jsonl", "manifest": "manifest.json",
     "factors": ["access", "task_line"],
     "prereg": "docs/research/acl2027_p13_phrasing_access_prereg_20261215.md"},
]

# Factors the programme can manipulate, used for the coverage matrix.
FACTORS = ["cell_subset", "order", "prior", "dest_kind", "dest_role", "candidatehood",
           "head_noun_overlap", "instruction_polarity", "task_line", "voice_P", "voice_M",
           "voice_O", "voice_T", "syntax_integrity", "content_presence", "difficulty",
           "rivals", "access", "representation", "shots", "position", "bank_type",
           "mention", "recency", "correctness", "task", "cell"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def index() -> dict[str, Any]:
    out = {"schema": "acl2027_bench_v1", "categories": CATEGORIES, "sets": [], "coverage": {}}
    for s in SETS:
        p = REPO / s["path"] / s["file"]
        entry = {k: s[k] for k in ("name", "category", "path", "file", "factors", "prereg")}
        entry["exists"] = p.is_file()
        if p.is_file():
            rows = read_rows(p)
            entry["rows"] = len(rows)
            entry["sha256"] = sha(p)
            entry["splits"] = sorted({r.get("split") for r in rows if r.get("split")})
            if rows:
                entry["row_keys"] = sorted(rows[0].keys())
        m = s.get("manifest")
        if m and (REPO / s["path"] / m).is_file():
            entry["manifest"] = json.loads((REPO / s["path"] / m).read_text())
        out["sets"].append(entry)
    for f in FACTORS:
        out["coverage"][f] = [e["name"] for e in out["sets"] if f in e["factors"]]
    BENCH.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def coverage() -> dict[str, Any]:
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.is_file() else index()
    names = [e["name"] for e in reg["sets"]]
    matrix = {}
    for f, holders in reg["coverage"].items():
        matrix[f] = {n: (n in holders) for n in names}
    uncovered = [f for f, holders in reg["coverage"].items() if not holders]
    single = [f for f, holders in reg["coverage"].items() if len(holders) == 1]
    return {"factors": len(reg["coverage"]), "uncovered": uncovered, "single_set": single,
            "matrix": matrix}


def check() -> dict[str, Any]:
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.is_file() else index()
    problems = []
    for e in reg["sets"]:
        data_path = REPO / e["path"] / e["file"]
        if not data_path.is_file():
            problems.append({"set": e["name"], "problem": "file missing"})
            continue
        rows = read_rows(data_path)
        if e.get("rows") is not None and len(rows) != e["rows"]:
            problems.append({"set": e["name"], "problem": f"rows {len(rows)} != registry {e['rows']}"})
        if e["category"] not in CATEGORIES:
            problems.append({"set": e["name"], "problem": f"unknown category {e['category']}"})
        if not e.get("prereg"):
            problems.append({"set": e["name"], "problem": "no pre-registration recorded"})
    return {"sets": len(reg["sets"]), "problems": problems, "ok": not problems}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("index", "coverage", "check"))
    a = p.parse_args()
    if a.cmd == "index":
        reg = index()
        print(json.dumps({e["name"]: e.get("rows") for e in reg["sets"]}, indent=1))
    elif a.cmd == "coverage":
        print(json.dumps(coverage(), indent=1))
    else:
        report = check()
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
