#!/usr/bin/env python3
"""Build an immutable-input manifest for external preregistration archiving."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--input", action="append", required=True)
    args = parser.parse_args()
    records = []
    for value in args.input:
        path = Path(value)
        if not path.is_file():
            raise SystemExit(f"missing archive input: {path}")
        records.append({
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    records.sort(key=lambda row: row["path"])
    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_status": "prepared_for_external_timestamp",
        "timestamp_authority": "pending_external_registry_or_TSA",
        "inputs": records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "inputs": len(records)}, indent=2))


if __name__ == "__main__":
    main()
