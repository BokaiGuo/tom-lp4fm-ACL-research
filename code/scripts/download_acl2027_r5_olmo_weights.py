#!/usr/bin/env python3
"""Download the R5 OLMo 2 panel weights at their pinned commits (no inference).

Reads ``runs/acl2027_r5_olmo2_panel_draft_20261122/panel_manifest.json`` and, for
each checkpoint, fetches every file of the repository at the pinned commit from
the mirror with resumable curl. Each weight file is verified against the LFS
sha256 the hub reports for that commit; a mismatch deletes the file and fails.

Checkpoints are downloaded one at a time; a completed checkpoint is recorded in
``weights/<checkpoint_id>/download_record.json`` and skipped on rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

MIRROR = "https://hf-mirror.com"
SKIP_SUFFIXES = (".md", ".gitattributes")


def api_files(repo_id: str, commit: str, mirror: str) -> list[dict]:
    """File list with sizes and LFS sha256 at ``commit`` via the hub tree API."""
    url = f"{mirror}/api/models/{repo_id}/tree/{commit}?recursive=true&expand=true"
    for attempt in range(10):
        try:
            with urlopen(Request(url, headers={"User-Agent": "tom-r5-download"}), timeout=60) as r:
                items = json.loads(r.read())
            return [i for i in items if i.get("type") == "file"]
        except Exception as exc:  # noqa: BLE001 - network retry
            print(f"tree retry {attempt + 1}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not list {repo_id}@{commit}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def curl(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-L", "--fail", "--retry", "200", "--retry-all-errors", "--retry-delay", "10",
                    "--connect-timeout", "30", "--speed-time", "300", "--speed-limit", "1024",
                    "-C", "-", "-sS", "-o", str(out), url], check=True)


def download_checkpoint(c: dict, root: Path, mirror: str) -> dict:
    dest = root / c["checkpoint_id"]
    record_path = dest / "download_record.json"
    if record_path.is_file():
        print(f"skip {c['checkpoint_id']}: already complete", flush=True)
        return json.loads(record_path.read_text())
    files = [f for f in api_files(c["repo_id"], c["commit"], mirror) if not f["path"].endswith(SKIP_SUFFIXES)]
    record = {"checkpoint_id": c["checkpoint_id"], "repo_id": c["repo_id"], "commit": c["commit"], "files": {}}
    for f in sorted(files, key=lambda x: x["path"]):
        path, size = f["path"], int(f.get("size", 0))
        lfs_sha = (f.get("lfs") or {}).get("oid")
        out = dest / path
        part = out.with_name(out.name + ".part")
        if not (out.is_file() and out.stat().st_size == size):
            print(f"{c['checkpoint_id']}: {path} ({size / 1e9:.2f} GB)", flush=True)
            for attempt in range(30):
                try:
                    curl(f"{mirror}/{c['repo_id']}/resolve/{c['commit']}/{path}", part)
                except subprocess.CalledProcessError as exc:
                    print(f"curl rc={exc.returncode}, resuming", file=sys.stderr, flush=True)
                if part.is_file() and part.stat().st_size == size:
                    break
                if part.is_file() and part.stat().st_size > size:
                    part.unlink()
                time.sleep(10)
            else:
                raise RuntimeError(f"{path}: size never reached {size}")
            part.rename(out)
        digest = file_sha256(out)
        if lfs_sha and digest != lfs_sha:
            out.unlink()
            raise RuntimeError(f"{c['checkpoint_id']}/{path}: sha256 {digest} != hub lfs {lfs_sha}")
        record["files"][path] = {"bytes": size, "sha256": digest, "verified_against_hub_lfs": bool(lfs_sha)}
    record["total_bytes"] = sum(v["bytes"] for v in record["files"].values())
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"done {c['checkpoint_id']}: {record['total_bytes'] / 1e9:.2f} GB", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--panel-dir", type=Path, default=Path("runs/acl2027_r5_olmo2_panel_draft_20261122"))
    parser.add_argument("--mirror", default=MIRROR)
    parser.add_argument("--only", nargs="*", help="checkpoint_ids to download (default: all)")
    args = parser.parse_args()
    panel_dir = args.repo.resolve() / args.panel_dir
    manifest = json.loads((panel_dir / "panel_manifest.json").read_text())
    for c in manifest["checkpoints"]:
        if args.only and c["checkpoint_id"] not in args.only:
            continue
        download_checkpoint(c, panel_dir / "weights", args.mirror.rstrip("/"))


if __name__ == "__main__":
    main()
