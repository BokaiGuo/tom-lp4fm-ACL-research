#!/usr/bin/env python3
"""R5 separate-panel renderer audit with the OLMo 2 tokenizer (tokenizer-only, no weights, no inference).

Implements the re-audit required by
``measurement_robustness_inference_only.R5_training_stage_panel`` of
``acl2027_workspace/behavioral_mainline_contract_20261122.json``.

The Experiment A and B banks were built and token-budget-matched against the
four-tokenizer primary panel. This audit re-checks them with the OLMo tokenizer:

* the joint prompt/candidate boundary does not retokenize, and all four
  candidates have equal continuation length (candidate plus newline);
* every control or cell stays within the frozen token-budget tolerance of its
  reference (A: relation-shuffled and irrelevant vs consistent C_sep=1 at the
  same world/representation/k; B: every cell vs AB in the same
  world/order/representation, explicit rule at the looser rule tolerance).

Rows that fail are listed as R5-ineligible. The primary banks are never
rebuilt for OLMo, because that would change the primary design.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

BUILD_ID = "acl2027_r5_olmo_tokenizer_audit_20261122"
CANDIDATE_ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
BUDGET_TOLERANCE = 0.03
RULE_TOLERANCE = 0.10


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def boundary(tok: Any, prompt: str, candidate: str) -> int | None:
    """Continuation length of `` candidate\\n`` after ``prompt``; None if the prompt retokenizes."""
    p = tok.encode(prompt, add_special_tokens=False)
    j = tok.encode(prompt + " " + candidate + "\n", add_special_tokens=False)
    if j[: len(p)] != p or len(j) == len(p):
        return None
    return len(j) - len(p)


def row_metrics(tok: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    lengths = {r: boundary(tok, row["prompt"], row["candidate_answers"][r]) for r in CANDIDATE_ROLES}
    ok = None not in lengths.values() and len(set(lengths.values())) == 1
    return {"prompt_token_count": len(tok.encode(row["prompt"], add_special_tokens=False)),
            "candidate_plus_newline_token_counts": lengths, "joint_boundary_equal_length": ok}


def budget_failures_a(rows: Sequence[Mapping[str, Any]], m: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, float]]:
    ref = {(r["world_id"], r["representation"], r["k"]): r["row_id"] for r in rows
           if r["bank_type"] == "consistent" and r["c_sep"] == 1.0}
    out = []
    for r in rows:
        if r["bank_type"] in {"relation_shuffled", "irrelevant"}:
            b = m[ref[(r["world_id"], r["representation"], r["k"])]]["prompt_token_count"]
            dev = abs(m[r["row_id"]]["prompt_token_count"] - b) / b
            if dev > BUDGET_TOLERANCE:
                out.append((r["row_id"], dev))
    return out


def budget_failures_b(rows: Sequence[Mapping[str, Any]], m: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, float]]:
    groups: dict[tuple, dict[str, str]] = defaultdict(dict)
    for r in rows:
        groups[(r["world_id"], r["order_index"], r["representation"])][r["cell"]] = r["row_id"]
    out = []
    for cells in groups.values():
        b = m[cells["AB"]]["prompt_token_count"]
        for cell, rid in cells.items():
            if cell == "AB" or cell.startswith("heldout_binary"):
                continue
            dev = abs(m[rid]["prompt_token_count"] - b) / b
            if dev > (RULE_TOLERANCE if cell == "explicit_rule" else BUDGET_TOLERANCE):
                out.append((rid, dev))
    return out


def audit_bank(tok: Any, label: str, path: Path) -> dict[str, Any]:
    rows = read_jsonl(path)
    experiment = "A" if "bank_type" in rows[0] else "B"
    m = {r["row_id"]: row_metrics(tok, r) for r in rows}
    boundary_fail = sorted(rid for rid, v in m.items() if not v["joint_boundary_equal_length"])
    budget_fail = (budget_failures_a if experiment == "A" else budget_failures_b)(rows, m)
    ineligible = sorted(set(boundary_fail) | {rid for rid, _ in budget_fail})
    strata = Counter((r["split"], r.get("cell") or r.get("bank_type")) for r in rows if r["row_id"] in ineligible)
    return {
        "label": label,
        "experiment": experiment,
        "bank": {"path": str(path), "sha256": sha256(path)},
        "row_count": len(rows),
        "checks": {
            "joint_boundary_equal_candidate_lengths": {"pass": not boundary_fail, "failure_count": len(boundary_fail),
                                                       "examples": boundary_fail[:5]},
            "token_budget_within_tolerance": {"pass": not budget_fail, "failure_count": len(budget_fail),
                                              "max_relative_deviation": round(max((d for _, d in budget_fail),
                                                                                  default=0.0), 6),
                                              "examples": [f"{rid}: {d:.4f}" for rid, d in budget_fail[:5]],
                                              "tolerance": BUDGET_TOLERANCE, "rule_tolerance": RULE_TOLERANCE},
        },
        "r5_ineligible_row_count": len(ineligible),
        "r5_ineligible_by_split_and_cell": {f"{a}/{b}": n for (a, b), n in sorted(strata.items())},
        "r5_ineligible_row_ids": ineligible,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--panel-dir", type=Path, default=Path("runs/acl2027_r5_olmo2_panel_draft_20261122"))
    parser.add_argument("--bank", action="append", nargs=2, metavar=("LABEL", "JSONL"))
    parser.add_argument("--output", type=Path, help="audit path (default: <panel-dir>/olmo_tokenizer_audit.json)")
    args = parser.parse_args()
    repo = args.repo.resolve()
    panel_dir = repo / args.panel_dir
    panel = json.loads((panel_dir / "panel_manifest.json").read_text(encoding="utf-8"))["checkpoints"]
    tok_hashes = {c["files"]["tokenizer.json"] for c in panel}
    if len(tok_hashes) != 1:
        raise SystemExit("OLMo checkpoints do not share one tokenizer.json; audit each separately")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(repo / panel[0]["local_tokenizer_path"]))
    banks = args.bank or [
        ["A_natural", "runs/acl2027_behavioral_mainline_banks_draft_20261122/experiment_a_banks.jsonl"],
        ["B_natural", "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122/experiment_b_banks.jsonl"],
        ["A_pseudoword", "runs/acl2027_r2_pseudoword_banks_draft_20261122/experiment_a_banks.jsonl"],
        ["B_pseudoword", "runs/acl2027_r2_pseudoword_experiment_b_draft_20261122/experiment_b_banks.jsonl"],
    ]
    results = [audit_bank(tok, label, repo / path) for label, path in banks]
    report = {
        "build_id": BUILD_ID,
        "scope": "tokenizer_only_no_model_weights_no_inference",
        "tokenizer": {"tokenizer_json_sha256": tok_hashes.pop(), "class": type(tok).__name__, "vocab_size": len(tok),
                      "shared_by_checkpoints": [c["checkpoint_id"] for c in panel]},
        "banks": results,
        "all_checks_pass": all(c["pass"] for b in results for c in b["checks"].values()),
        "policy": "Failing rows are R5-ineligible and excluded from the OLMo panel only; primary banks are not rebuilt.",
        "scoring_authorized": False,
        "claim_eligible": False,
    }
    out_path = (repo / args.output) if args.output else panel_dir / "olmo_tokenizer_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_checks_pass": report["all_checks_pass"],
                      "banks": {b["label"]: {k: v["failure_count"] for k, v in b["checks"].items()} |
                                {"ineligible": b["r5_ineligible_row_count"], "rows": b["row_count"]}
                                for b in results}}, indent=2))


if __name__ == "__main__":
    main()
