#!/usr/bin/env python3
"""Audit full balanced dual-interface outputs without changing scientific data."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
DEFAULT_RUNS = {
    "qwen25_7b_instruct": "results/acl2027/dual_interface_balanced_qwen_120w_20261120",
    "llama32_3b_instruct": "results/acl2027/dual_interface_balanced_llama_120w_20261121",
    "mistral7b_instruct": "results/acl2027/dual_interface_balanced_mistral_120w_20261121",
    "phi35_mini_instruct": "results/acl2027/dual_interface_balanced_phi_120w_20261121",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute(scores: dict[str, Any]) -> dict[str, Any]:
    values = {role: float(scores[role]) for role in ROLES}
    belief = values["queried_belief"]
    competitors = {k: v for k, v in values.items() if k != "queried_belief"}
    maximum = max(values.values())
    winners = [role for role in ROLES if values[role] == maximum]
    p = int(belief > values["reality"])
    f = int(belief > max(competitors.values()))
    return {
        "P": p,
        "F": f,
        "H": p * (1 - f),
        "W": winners[0] if len(winners) == 1 else "TIE",
        "V": max(competitors.values()) - belief,
    }


def audit_run(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "interface_diagnostic.jsonl"
    rows = [json.loads(line) for line in path.open() if line.strip()]
    per_world = Counter(row["world_id"] for row in rows)
    mismatch_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    lengths = 0
    updates = {row.get("parameter_update_count", 0) for row in rows}
    fingerprints = all(
        row.get("model_analysis_id") is not None
        and row.get("parameter_update_count") == 0
        for row in rows
    )
    for row in rows:
        for arm_name, arm in row["scoring_arms"].items():
            counts = arm["candidate_token_counts"]
            if len(set(counts.values())) != 1:
                lengths += 1
            got = recompute(arm["candidate_sequence_logprob_sum"])
            for field in ("P", "F", "H", "W"):
                if got[field] != arm[field]:
                    mismatch_counts[field] += 1
                    if len(examples) < 5:
                        examples.append({"world_id": row["world_id"], "arm": arm_name, "field": field, "stored": arm[field], "recomputed": got[field]})
            if abs(got["V"] - float(arm["V"])) > 1e-12:
                mismatch_counts["V"] += 1
                if len(examples) < 5:
                    examples.append({"world_id": row["world_id"], "arm": arm_name, "field": "V", "stored": arm["V"], "recomputed": got["V"]})
    return {
        "run_dir": str(run_dir),
        "input_sha256": sha256(path),
        "rows": len(rows),
        "worlds": len(per_world),
        "rows_per_world_unique": sorted(set(per_world.values())),
        "all_rows_per_world_8": all(value == 8 for value in per_world.values()),
        "length_mismatch_arms": lengths,
        "scoring_recompute_mismatch_counts": dict(mismatch_counts),
        "scoring_recompute_exact": not mismatch_counts,
        "parameter_update_values": sorted(updates),
        "all_zero_parameter_updates": updates == {0},
        "fingerprint_and_update_invariant": fingerprints,
        "mismatch_examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {name: audit_run(args.repo_root / rel) for name, rel in DEFAULT_RUNS.items()}
    global_checks = {
        "all_rows_960": all(item["rows"] == 960 for item in runs.values()),
        "all_worlds_120": all(item["worlds"] == 120 for item in runs.values()),
        "all_rows_per_world_8": all(item["all_rows_per_world_8"] for item in runs.values()),
        "all_lengths_equal": all(item["length_mismatch_arms"] == 0 for item in runs.values()),
        "all_recompute_exact": all(item["scoring_recompute_exact"] for item in runs.values()),
        "all_zero_updates": all(item["all_zero_parameter_updates"] for item in runs.values()),
        "all_fingerprints_match": all(item["fingerprint_and_update_invariant"] for item in runs.values()),
        "claim_eligible": False,
    }
    result = {
        "schema_version": "acl2027_balanced_interface_invariant_audit_v2",
        "artifact_status": "exploratory_not_gate_evidence",
        "models": runs,
        "global": global_checks,
        "interpretation": "All computational invariants are evaluated from the frozen JSONL outputs; claim eligibility remains false because external authorization and human evidence gates are not computationally substitutable.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(global_checks, sort_keys=True))


if __name__ == "__main__":
    main()
