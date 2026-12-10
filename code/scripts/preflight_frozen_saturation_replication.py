#!/usr/bin/env python3
"""Verify a complete model and the immutable saturation replication protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FROZEN = {
    "manifest": (
        Path("results/oral_readiness_pack_20260707/stage52_independent_saturation_20260804/stage52_independent_saturation_manifest.jsonl"),
        "4f26e34732c6d17c31ff7455952b58cfb66aa863114ecde3ef4c6d8110c6e137",
    ),
    "scorer": (
        Path("scripts/score_logprobs.py"),
        "4c1f22454f40f01eb3d8a825d44505357281e46eb29eb992b529f044b1e6f972",
    ),
    "audit": (
        Path("scripts/build_stage52_independent_saturation_gate.py"),
        "6b20754847dd2ca565fcf53a4d0b7d29355275671529d995c67eaa7e04d1ba8a",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--replication-label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model = Path(args.model)
    index_path = model / "model.safetensors.index.json"
    shards: list[str] = []
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted(set(index.get("weight_map", {}).values()))
    missing = [name for name in shards if not (model / name).is_file()]
    model_complete = bool(shards) and not missing and (model / "config.json").is_file()

    checks = {}
    frozen_ok = True
    for label, (path, expected) in FROZEN.items():
        actual = sha256(path) if path.is_file() else None
        match = actual == expected
        frozen_ok &= match
        checks[label] = {
            "path": str(path), "expected_sha256": expected,
            "actual_sha256": actual, "match": match,
        }
    n_rows = sum(1 for _ in FROZEN["manifest"][0].open(encoding="utf-8"))
    frozen_ok &= n_rows == 1440
    ready = frozen_ok and model_complete
    result = {
        "decision": "frozen_saturation_replication_ready" if ready else "frozen_saturation_replication_blocked",
        "replication_label": args.replication_label,
        "model_id": args.model_id,
        "model_snapshot": str(model.resolve()),
        "model_complete": model_complete,
        "n_shards": len(shards),
        "missing_shards": missing,
        "weight_bytes": sum((model / name).stat().st_size for name in shards if (model / name).is_file()),
        "manifest_rows": n_rows,
        "frozen_checks": checks,
        "no_prompt_change": True,
        "no_refit": True,
        "no_gate_change": True,
        "allowed_now": "Run the frozen replication." if ready else "Repair artifact completeness only.",
        "forbidden_now": "Do not rebuild stimuli, refit costs, change gates, or interpret an incomplete run.",
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not ready:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
