#!/usr/bin/env python3
"""Validate the external benchmark registry before any ingestion or scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ALLOWED_TIERS = {"A/B", "B/C", "B", "C"}
REQUIRED = {"id", "tier", "role", "official_source", "license_or_version_status", "independent_unit"}


def validate(registry: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    benchmarks = registry.get("benchmarks")
    if not isinstance(benchmarks, list) or not benchmarks:
        errors.append("benchmarks must be a non-empty list")
        benchmarks = []
    ids: set[str] = set()
    for index, item in enumerate(benchmarks):
        if not isinstance(item, dict):
            errors.append(f"benchmarks[{index}] is not an object")
            continue
        missing = sorted(REQUIRED - item.keys())
        if missing:
            errors.append(f"benchmarks[{index}] missing {missing}")
        item_id = item.get("id")
        if item_id in ids:
            errors.append(f"duplicate benchmark id: {item_id}")
        ids.add(item_id)
        if item.get("tier") not in ALLOWED_TIERS:
            errors.append(f"{item_id}: unsupported tier {item.get('tier')!r}")
        parent = item.get("parent_dataset")
        if parent is not None and not isinstance(parent, (str, list)):
            errors.append(f"{item_id}: parent_dataset must be null, string, or list")
        if parent is not None and item.get("independent_unit") == "parent_benchmark_cluster":
            # This is allowed, but must never be promoted as an independent source.
            pass
    policy = registry.get("policy", {})
    if policy.get("reuse_released_annotations_by_default") is not True:
        errors.append("reuse_released_annotations_by_default must be true")
    if policy.get("human_gate_required_before_natural_claim") is not True:
        errors.append("human_gate_required_before_natural_claim must be true")
    rules = registry.get("promotion_rules", [])
    if not any("Derived benchmarks" in str(rule) for rule in rules):
        errors.append("promotion rules must prohibit counting derived benchmarks as independent")
    return {"valid": not errors, "n_benchmarks": len(benchmarks), "benchmark_ids": sorted(ids), "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=Path("acl2027_workspace/external_benchmark_registry_20261121.json"))
    args = parser.parse_args()
    result = validate(json.loads(args.registry.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
