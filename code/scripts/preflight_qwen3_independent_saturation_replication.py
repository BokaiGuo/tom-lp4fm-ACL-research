#!/usr/bin/env python3
"""Audit the frozen inputs for the Qwen3-8B saturation replication."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FROZEN = {
    "manifest": (
        "results/oral_readiness_pack_20260707/"
        "stage52_independent_saturation_20260804/"
        "stage52_independent_saturation_manifest.jsonl",
        "4f26e34732c6d17c31ff7455952b58cfb66aa863114ecde3ef4c6d8110c6e137",
    ),
    "scorer": (
        "scripts/score_logprobs.py",
        "4c1f22454f40f01eb3d8a825d44505357281e46eb29eb992b529f044b1e6f972",
    ),
    "audit": (
        "scripts/build_stage52_independent_saturation_gate.py",
        "6b20754847dd2ca565fcf53a4d0b7d29355275671529d995c67eaa7e04d1ba8a",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_inventory(model: Path) -> dict[str, object]:
    index_path = model / "model.safetensors.index.json"
    if not index_path.is_file():
        return {
            "complete": False,
            "reason": "missing_model_safetensors_index",
            "snapshot": str(model.resolve()),
        }
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set(index.get("weight_map", {}).values()))
    missing = [name for name in shards if not (model / name).is_file()]
    return {
        "complete": bool(shards) and not missing and (model / "config.json").is_file(),
        "snapshot": str(model.resolve()),
        "n_shards": len(shards),
        "missing_shards": missing,
        "weight_bytes": sum((model / name).stat().st_size for name in shards if (model / name).is_file()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    checks: dict[str, object] = {}
    frozen_ok = True
    for label, (name, expected) in FROZEN.items():
        path = Path(name)
        actual = sha256(path) if path.is_file() else None
        match = actual == expected
        frozen_ok &= match
        checks[label] = {
            "path": name,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "match": match,
        }

    manifest = Path(FROZEN["manifest"][0])
    n_rows = sum(1 for _ in manifest.open(encoding="utf-8")) if manifest.is_file() else 0
    row_count_ok = n_rows == 1440
    frozen_ok &= row_count_ok
    model = model_inventory(Path(args.model))
    ready = frozen_ok and bool(model["complete"])
    result = {
        "decision": "qwen3_frozen_replication_ready" if ready else "qwen3_frozen_replication_blocked",
        "protocol": "exact_stage52_manifest_scorer_and_audit_reuse",
        "no_prompt_change": True,
        "no_refit": True,
        "no_gate_change": True,
        "manifest_rows": n_rows,
        "manifest_row_count_ok": row_count_ok,
        "frozen_checks": checks,
        "model": model,
        "allowed_now": "Run the frozen Qwen3-8B replication." if ready else "Repair artifact completeness only; do not score or interpret a scientific result.",
        "forbidden_now": "Do not rebuild stimuli, refit primitive costs, change gates, or interpret an incomplete run.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not ready:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
