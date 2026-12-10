#!/usr/bin/env python3
"""Audit frozen model files against ModelScope manifests without downloading weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen25_7b_instruct": (
        "Qwen/Qwen2.5-7B-Instruct",
        ROOT / "runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
    ),
    "llama32_3b_instruct": (
        "LLM-Research/Llama-3.2-3B-Instruct",
        ROOT / "runs/stage65_llama32_3b_cross_family_20260930/model",
    ),
    "mistral7b_instruct_v03": (
        "LLM-Research/Mistral-7B-Instruct-v0.3",
        ROOT / "runs/stage64_mistral7b_independent_topology_20260930/model",
    ),
    "phi35_mini_instruct": (
        "LLM-Research/Phi-3.5-mini-instruct",
        ROOT / "runs/coling2027_frozen_model_panel_20261008/phi35_model",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(model_id: str, cache_name: str) -> tuple[dict, str]:
    url = (
        "https://modelscope.cn/api/v1/models/"
        + urllib.parse.quote(model_id, safe="/")
        + "/repo/files?Revision=master"
    )
    cache = Path("/tmp") / f"{cache_name}_modelscope_manifest.json"
    if cache.is_file():
        raw = cache.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read()
    except OSError:
        # The desktop sandbox may deny Python DNS while wget is allowed.  A
        # pre-fetched manifest is equivalent read-only evidence and is hashed.
        raw = cache.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def audit_one(model_id: str, local: Path, cache_name: str) -> dict:
    payload, manifest_sha = fetch(model_id, cache_name)
    files = payload.get("Data", {}).get("Files", [])
    remote = {entry["Name"]: entry for entry in files}
    local_files = {p.name: p for p in local.iterdir() if p.is_file()} if local.is_dir() else {}
    comparisons = {}
    for name, entry in sorted(remote.items()):
        candidate = local_files.get(name)
        # ModelScope exposes the Mistral SentencePiece file as tokenizer.model.v3;
        # the frozen snapshot uses the equivalent tokenizer.model filename.
        if candidate is None and name == "tokenizer.model.v3":
            candidate = local_files.get("tokenizer.model")
        comparisons[name] = {
            "remote_sha256": entry.get("Sha256"),
            "remote_size": entry.get("Size"),
            "remote_revision": entry.get("Revision"),
            "local_present": candidate is not None,
            "local_sha256": sha256(candidate) if candidate else None,
            "local_size": candidate.stat().st_size if candidate else None,
            "matches": bool(candidate and sha256(candidate) == entry.get("Sha256") and candidate.stat().st_size == entry.get("Size")),
        }
    checked = list(comparisons.values())
    runtime_names = {
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer.model.v3",
    } | {name for name in remote if name.endswith(".safetensors")}
    runtime_checked = [comparisons[name] for name in runtime_names if name in comparisons]
    return {
        "model_id": model_id,
        "local_path": str(local),
        "local_path_exists": local.is_dir(),
        "modelscope_manifest_sha256": manifest_sha,
        "modelscope_manifest_file_count": len(files),
        "modelscope_file_revisions": sorted({e.get("Revision") for e in files if e.get("Revision")}),
        "files": comparisons,
        "all_modelscope_files_match": bool(checked) and all(item["matches"] for item in checked),
        "runtime_files_match": bool(runtime_checked) and all(item["matches"] for item in runtime_checked),
        "runtime_file_names": sorted(runtime_names & set(comparisons)),
        "matched_file_count": sum(item["matches"] for item in checked),
        "checked_file_count": len(checked),
        "local_extra_files": sorted(set(local_files) - set(remote)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = {
        "decision": "frozen_model_panel_modelscope_manifest_audit_complete",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "ModelScope repository file manifests at Revision=master; no weights downloaded",
        "models": {
            name: audit_one(
                model_id,
                local,
                {"qwen25_7b_instruct": "qwen", "llama32_3b_instruct": "llama", "mistral7b_instruct_v03": "mistral", "phi35_mini_instruct": "phi"}[name],
            )
            for name, (model_id, local) in MODELS.items()
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "all_match": all(m["all_modelscope_files_match"] for m in report["models"].values())}, indent=2))


if __name__ == "__main__":
    main()
