#!/usr/bin/env python3
"""Audit local availability and integrity of registered external benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_candidates(repo_root: Path, benchmark_id: str) -> list[Path]:
    roots = {
        "FANToM-v1": [repo_root / "external/fantom-main", repo_root / "external/fantom"],
        "OpenToM-normal": [repo_root / "external/opentom-official"],
        "ToMi": [repo_root / "external/tomi-official"],
        "ToMBench": [repo_root / "external/tombench-official"],
        "Hi-ToM": [repo_root / "external/hi-tom-official"],
        "BigToM": [repo_root / "external/bigtom-official"],
        "COMMON-ToM": [repo_root / "external/common-tom-official"],
        "MuSeToM": [repo_root / "external/musetom-official"],
        "Percept-ToM-extensions": [repo_root / "external/percept-tom-official"],
    }
    files: list[Path] = []
    for root in roots.get(benchmark_id, []):
        if root.is_dir():
            files.extend(path for path in root.rglob("*") if path.is_file() and path.name != ".gitkeep")
    return sorted(files)


def audit_item(repo_root: Path, item: dict[str, Any]) -> dict[str, Any]:
    files = find_candidates(repo_root, item["id"])
    hashes = item.get("official_data_hashes", {})
    hash_checks: dict[str, bool] = {}
    for name, expected in hashes.items():
        matches = [path for path in files if path.name == name]
        hash_checks[name] = any(sha256(path) == expected for path in matches)
    has_license = any(path.name.lower() in {"license", "license.txt", "license.md"} for path in files)
    return {
        "id": item["id"],
        "tier": item["tier"],
        "role": item["role"],
        "parent_dataset": item.get("parent_dataset"),
        "official_source": item["official_source"],
        "mirror_used": item.get("mirror_used"),
        "local_file_count": len(files),
        "local_files_preview": [str(path.relative_to(repo_root)) for path in files[:8]],
        "license_file_present": has_license,
        "declared_hash_checks": hash_checks,
        "all_declared_hashes_match": all(hash_checks.values()) if hash_checks else None,
        "snapshot_ready": bool(files) and (all(hash_checks.values()) if hash_checks else False) and has_license,
        "primary_gate_eligible_now": False,
        "reason": "Human provenance/insertion validation remains required before any natural primary claim.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--registry", type=Path, default=Path("acl2027_workspace/external_benchmark_registry_20261121.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    items = [audit_item(args.repo_root, item) for item in registry["benchmarks"]]
    result = {
        "schema_version": "acl2027_external_benchmark_snapshot_audit_v1",
        "artifact_status": "read_only_snapshot_audit_not_scientific_evidence",
        "registry": str(args.registry),
        "benchmarks": items,
        "summary": {
            "n_registered": len(items),
            "n_snapshot_ready": sum(item["snapshot_ready"] for item in items),
            "n_primary_gate_eligible": sum(item["primary_gate_eligible_now"] for item in items),
            "n_missing_local_snapshot": sum(item["local_file_count"] == 0 for item in items),
            "human_gate_required": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
