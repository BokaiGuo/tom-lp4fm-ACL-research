#!/usr/bin/env python3
"""Register a downloaded checkpoint in the exploratory panel.

Computes the same fingerprint the frozen runner verifies (per-file sha256 plus weight
shard sizes) and appends an entry to
``runs/acl2027_extended_panel_20261209/panel_extended.json``. Existing entries are kept;
re-registering the same analysis id replaces it.

Usage:
  python3 scripts/acl2027_register_extended_model.py \
      --analysis-id qwen3_14b_instruct --model-id Qwen/Qwen3-14B \
      --path /home/gbk/code/ToM/runs/acl2027_extended_panel_20261211/Qwen3-14B

The entry is never claim-eligible; it only lets the exploratory scorer load a checkpoint
that was not in the frozen panel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PANEL = REPO / "runs/acl2027_extended_panel_20261209/panel_extended.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--revision", default="modelscope-snapshot")
    a = p.parse_args()

    root = a.path.resolve()
    if not (root / "config.json").is_file():
        raise SystemExit(f"{root}: no config.json — download incomplete")
    files = sorted(f for f in root.iterdir()
                   if f.is_file() and not f.name.startswith(".") and f.name != "README.md")
    fingerprint = {f.name: sha256(f) for f in files}
    shards = [{"name": f.name, "bytes": f.stat().st_size} for f in files if f.suffix == ".safetensors"]
    cfg = json.loads((root / "config.json").read_text())
    entry = {
        "analysis_id": a.analysis_id,
        "model_id": a.model_id,
        "precision": "bfloat16",
        "quantization_allowed": False,
        "runtime_ready": True,
        "revision_resolved": True,
        "revision": a.revision,
        "local_path": str(root),
        "local_fingerprint": {"local_files_sha256": fingerprint, "weight_shards": shards},
        "note": "exploratory extension; not part of the frozen primary panel",
        "config": {k: cfg.get(k) for k in ("model_type", "num_hidden_layers", "hidden_size", "torch_dtype")},
    }
    panel = json.loads(PANEL.read_text()) if PANEL.is_file() else {"schema": "acl2027_exploratory_panel_v1", "models": []}
    panel["models"] = [m for m in panel["models"] if m["analysis_id"] != a.analysis_id] + [entry]
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    PANEL.write_text(json.dumps(panel, indent=2) + "\n")
    print(json.dumps({"registered": a.analysis_id, "files": len(fingerprint), "shards": len(shards),
                      "layers": entry["config"]["num_hidden_layers"], "panel": str(PANEL.relative_to(REPO))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
