#!/usr/bin/env python3
"""Verify every byte-level artifact recorded in a research environment lock."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_lock(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for collection in ("artifacts", "command_logs"):
        records = payload.get(collection)
        if not isinstance(records, list):
            errors.append(f"{collection} must be a list")
            continue
        for index, record in enumerate(records):
            prefix = f"{collection}[{index}]"
            if not isinstance(record, dict):
                errors.append(f"{prefix} must be an object")
                continue
            raw_path = record.get("resolved_path") or record.get("path")
            if not isinstance(raw_path, str) or not raw_path:
                errors.append(f"{prefix} has no path")
                continue
            path = Path(raw_path)
            identity = str(path.resolve())
            if identity in seen:
                errors.append(f"duplicate locked path: {identity}")
                continue
            seen.add(identity)
            if not path.is_file():
                errors.append(f"missing locked file: {identity}")
                continue
            observed_size = path.stat().st_size
            if observed_size != record.get("size_bytes"):
                errors.append(
                    f"size mismatch: {identity}: "
                    f"locked={record.get('size_bytes')} observed={observed_size}"
                )
                continue
            observed_sha = sha256_file(path)
            if observed_sha != record.get("sha256"):
                errors.append(
                    f"sha256 mismatch: {identity}: "
                    f"locked={record.get('sha256')} observed={observed_sha}"
                )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", required=True)
    args = parser.parse_args()
    lock_path = Path(args.lock)
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    errors = verify_lock(payload)
    report = {
        "lock": str(lock_path.resolve()),
        "artifact_count": len(payload.get("artifacts", [])),
        "command_log_count": len(payload.get("command_logs", [])),
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
