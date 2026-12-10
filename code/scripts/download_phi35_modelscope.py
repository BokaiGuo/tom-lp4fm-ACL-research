#!/usr/bin/env python3
"""Resume the frozen Phi-3.5 snapshot from ModelScope with robust ranges."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path


MODEL_ID = "LLM-Research/Phi-3.5-mini-instruct"
DEFAULT_LOCAL_DIR = "runs/coling2027_frozen_model_panel_20261008/phi35_model"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--parallel-ranges", type=int, default=16)
    parser.add_argument("--parallel-threshold-mb", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--retry-count", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.parallel_ranges <= 16:
        parser.error("--parallel-ranges must be between 1 and 16")
    if args.parallel_threshold_mb < 1:
        parser.error("--parallel-threshold-mb must be positive")

    os.environ["MODELSCOPE_DOWNLOAD_PARALLELS"] = str(args.parallel_ranges)
    # ModelScope 1.31 has an uninitialized-range bug when tiny files are sent
    # through its parallel downloader.  Keep small metadata/tokenizer files on
    # the serial path and reserve range downloads for the weight shards.
    os.environ["MODELSCOPE_PARALLEL_DOWNLOAD_THRESHOLD_MB"] = str(
        args.parallel_threshold_mb
    )

    from modelscope.hub.snapshot_download import snapshot_download
    file_download = importlib.import_module("modelscope.hub.file_download")

    # The public ModelScope CDN occasionally has gaps longer than its SDK's
    # 60-second default. Preserve range files and retry rather than restarting
    # a multi-gigabyte shard.
    file_download.API_FILE_DOWNLOAD_TIMEOUT = args.timeout_seconds
    file_download.API_FILE_DOWNLOAD_RETRY_TIMES = args.retry_count

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    resolved = snapshot_download(
        model_id=MODEL_ID,
        revision="master",
        local_dir=str(local_dir),
        max_workers=2,
        # Range files are already isolated under ``local_dir``.  Disabling the
        # SDK lock also lets an interrupted job resume when ModelScope leaves
        # a stale zero-byte repository lock behind.
        enable_file_lock=False,
    )
    print(f"ModelScope snapshot complete: {resolved}")


if __name__ == "__main__":
    main()
