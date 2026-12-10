#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPTIONAL_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
]


def _cache_root() -> Path:
    import os

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache/huggingface/hub"


def _cache_dir(model: str) -> Path:
    return _cache_root() / ("models--" + model.replace("/", "--"))


def _head(url: str, timeout: int, attempts: int = 1, retry_delay: int = 10) -> tuple[int, dict[str, str]]:
    request = Request(
        url,
        method="HEAD",
        headers={"User-Agent": "curl/8.5.0", "Accept": "*/*"},
    )
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.status, {
                    key.lower(): value for key, value in response.headers.items()
                }
        except HTTPError as exc:
            if exc.code == 404 or attempt >= attempts:
                raise
            print(
                f"head retry {attempt}/{attempts} url={url} http={exc.code}",
                file=sys.stderr,
                flush=True,
            )
        except (OSError, URLError) as exc:
            if attempt >= attempts:
                raise
            print(
                f"head retry {attempt}/{attempts} url={url} error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        time.sleep(retry_delay)
    raise RuntimeError(f"unreachable HEAD retry exhaustion for {url}")


def _get_json(url: str, timeout: int) -> dict:
    request = Request(url, headers={"User-Agent": "curl/8.5.0", "Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _commit_for_model(
    model: str,
    mirror: str,
    timeout: int,
    attempts: int,
    retry_delay: int,
) -> str:
    url = f"{mirror.rstrip('/')}/{model}/resolve/main/config.json"
    _status, headers = _head(url, timeout, attempts, retry_delay)
    commit = headers.get("x-repo-commit", "").strip()
    if not commit:
        raise RuntimeError(f"Could not read x-repo-commit from {url}")
    return commit


def _remote_exists(url: str, timeout: int, attempts: int, retry_delay: int) -> tuple[bool, int]:
    try:
        _status, headers = _head(url, timeout, attempts, retry_delay)
        value = headers.get("x-linked-size") or headers.get("content-length") or "0"
        return True, int(value)
    except HTTPError as exc:
        if exc.code == 404:
            return False, 0
        raise
    except URLError:
        raise


def _curl_download(url: str, output: Path, retries: int, retry_delay: int, timeout: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-L",
        "--fail",
        "--retry",
        str(retries),
        "--retry-all-errors",
        "--retry-connrefused",
        "--retry-delay",
        str(retry_delay),
        "--connect-timeout",
        str(timeout),
        "--speed-time",
        "300",
        "--speed-limit",
        "1024",
        "-C",
        "-",
        "-o",
        str(output),
        url,
    ]
    subprocess.run(cmd, check=True)


def _download_file(
    model: str,
    filename: str,
    mirror: str,
    snapshot_dir: Path,
    retries: int,
    retry_delay: int,
    timeout: int,
    max_attempts: int,
    resume_sleep: int,
) -> bool:
    url = f"{mirror.rstrip('/')}/{model}/resolve/main/{filename}"
    exists, expected = _remote_exists(url, timeout, max_attempts, resume_sleep)
    if not exists:
        return False
    final = snapshot_dir / filename
    if final.exists() and not expected and final.stat().st_size > 0:
        print(f"exists {filename} bytes={final.stat().st_size} expected=unknown", flush=True)
        return True
    if final.exists() and final.stat().st_size == expected:
        print(f"exists {filename} bytes={expected}", flush=True)
        return True
    part = final.with_suffix(final.suffix + ".part")
    if final.exists() and final.stat().st_size != expected:
        final.rename(part)
    print(f"download {filename} expected={expected}", flush=True)
    attempt = 1
    while True:
        actual_before = part.stat().st_size if part.exists() else 0
        if expected and actual_before == expected:
            break
        if expected and actual_before > expected:
            raise RuntimeError(
                f"size exceeds expected for {filename}: expected={expected} actual={actual_before}"
            )
        print(
            f"download_attempt={attempt} filename={filename} actual={actual_before} expected={expected}",
            flush=True,
        )
        try:
            _curl_download(url, part, retries, retry_delay, timeout)
        except subprocess.CalledProcessError as exc:
            print(
                f"curl exited for {filename}: rc={exc.returncode}; checking resumable size",
                file=sys.stderr,
                flush=True,
            )
        actual = part.stat().st_size if part.exists() else 0
        if not expected or actual == expected:
            break
        if actual > expected:
            raise RuntimeError(f"size mismatch for {filename}: expected={expected} actual={actual}")
        if attempt >= max_attempts:
            raise RuntimeError(
                f"partial download did not reach expected size for {filename}: "
                f"expected={expected} actual={actual} attempts={attempt}"
            )
        time.sleep(resume_sleep)
        attempt += 1
    part.rename(final)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a Hugging Face snapshot via hf-mirror direct links.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mirror", default="https://hf-mirror.com")
    parser.add_argument("--retries", type=int, default=200)
    parser.add_argument("--retry-delay", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--max-download-attempts", type=int, default=300)
    parser.add_argument("--resume-sleep", type=int, default=10)
    parser.add_argument("--metadata-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commit = _commit_for_model(
        args.model,
        args.mirror,
        args.timeout,
        args.max_download_attempts,
        args.resume_sleep,
    )
    model_dir = _cache_dir(args.model)
    snapshot_dir = model_dir / "snapshots" / commit
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "refs").mkdir(parents=True, exist_ok=True)
    (model_dir / "refs/main").write_text(commit, encoding="utf-8")
    print(f"model={args.model}", flush=True)
    print(f"commit={commit}", flush=True)
    print(f"snapshot_dir={snapshot_dir}", flush=True)

    downloaded = []
    for filename in OPTIONAL_FILES:
        try:
            if _download_file(
                args.model,
                filename,
                args.mirror,
                snapshot_dir,
                args.retries,
                args.retry_delay,
                args.timeout,
                args.max_download_attempts,
                args.resume_sleep,
            ):
                downloaded.append(filename)
        except HTTPError as exc:
            if exc.code == 404:
                continue
            raise

    index_path = snapshot_dir / "model.safetensors.index.json"
    if not args.metadata_only:
        if not index_path.exists():
            raise RuntimeError(f"Missing model.safetensors.index.json for {args.model}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted(set(index.get("weight_map", {}).values()))
        for shard in shards:
            if _download_file(
                args.model,
                shard,
                args.mirror,
                snapshot_dir,
                args.retries,
                args.retry_delay,
                args.timeout,
                args.max_download_attempts,
                args.resume_sleep,
            ):
                downloaded.append(shard)

    manifest = {
        "model": args.model,
        "mirror": args.mirror,
        "commit": commit,
        "snapshot_dir": str(snapshot_dir),
        "metadata_only": args.metadata_only,
        "downloaded_or_existing": downloaded,
    }
    (snapshot_dir / "mirror_download_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"download_hf_mirror_snapshot failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
