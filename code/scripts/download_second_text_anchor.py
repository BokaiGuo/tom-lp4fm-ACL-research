#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _cache_root() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache/huggingface/hub"


def _cache_dir(model: str) -> Path:
    return _cache_root() / ("models--" + model.replace("/", "--"))


def _snapshot_dir(model: str) -> Path | None:
    model_dir = _cache_dir(model)
    ref = model_dir / "refs/main"
    if ref.exists():
        candidate = model_dir / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if candidate.exists():
            return candidate
    snapshots = sorted((model_dir / "snapshots").glob("*"))
    snapshots = [path for path in snapshots if path.is_dir()]
    return snapshots[-1] if snapshots else None


def _missing_patterns(model: str) -> list[str]:
    snapshot = _snapshot_dir(model)
    if snapshot is None:
        return [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "model.safetensors.index.json",
            "*.safetensors",
        ]
    index_path = snapshot / "model.safetensors.index.json"
    if not index_path.exists():
        return ["model.safetensors.index.json", "*.safetensors"]
    index = _read_json(index_path)
    files = sorted(set(index.get("weight_map", {}).values()))
    missing = [name for name in files if not (snapshot / name).exists()]
    essentials = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ]
    missing_essentials = [name for name in essentials if not (snapshot / name).exists()]
    return missing_essentials + missing


def _download_once(model: str, patterns: list[str], max_workers: int) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model,
            allow_patterns=patterns,
            max_workers=max_workers,
            resume_download=True,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download missing files for a second text-only anchor.")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--sleep-seconds", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    if os.environ.get("HF_ENDPOINT"):
        print(f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}", flush=True)

    for attempt in range(1, args.retries + 1):
        patterns = _missing_patterns(args.model)
        if not patterns:
            print(f"download complete for {args.model}: no missing files", flush=True)
            return
        print(
            f"attempt {attempt}/{args.retries}: downloading {args.model} patterns={patterns}",
            flush=True,
        )
        try:
            snapshot = _download_once(args.model, patterns, args.max_workers)
            print(f"snapshot_download returned {snapshot}", flush=True)
            if not _missing_patterns(args.model):
                print(f"download complete for {args.model}", flush=True)
                return
        except Exception as exc:  # noqa: BLE001 - downloader should log and retry.
            print(f"download attempt failed: {type(exc).__name__}: {exc}", flush=True)
        if attempt < args.retries:
            time.sleep(args.sleep_seconds)
    print(f"download incomplete after {args.retries} attempts for {args.model}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
