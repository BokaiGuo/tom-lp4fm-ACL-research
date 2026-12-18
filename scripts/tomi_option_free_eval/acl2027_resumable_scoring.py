"""Chunked, resumable output for the ACL-2027 scoring runners.

Rows are scored in target order and written in chunks of ``chunk_size``. Each
chunk is written to a temporary file, then renamed into place, and only after
that is ``progress.json`` rewritten (also by rename) to list the chunk with its
sha256. A crash therefore leaves at most one unlisted chunk file, which is
ignored and overwritten.

``progress.json`` records the run identity: bank sha256, model identity,
evidence class, and the sha256 of the ordered target ``row_id`` list. A resume
with any of these different is refused, as is a resume where a listed chunk is
missing or its hash differs. ``finish`` concatenates the chunks into
``scores.jsonl`` in target order and checks that it covers every target once.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PROGRESS = "progress.json"
CHUNK_DIR = "chunks"


class ResumeError(RuntimeError):
    """Raised when existing output cannot be resumed safely."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def targets_sha(row_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(row_ids).encode("utf-8")).hexdigest()


class ChunkedOutput:
    def __init__(self, out_dir: Path, identity: Mapping[str, Any], row_ids: Sequence[str], chunk_size: int,
                 resume: bool) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.out = out_dir
        self.chunks = out_dir / CHUNK_DIR
        self.row_ids = list(row_ids)
        if len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("target row_ids are not unique")
        self.identity = {**identity, "targets_sha256": targets_sha(self.row_ids), "target_count": len(self.row_ids),
                         "chunk_size": chunk_size}
        self.chunk_size = chunk_size
        self.done: list[dict[str, Any]] = []
        progress = out_dir / PROGRESS
        if progress.is_file() or (out_dir / "scores.jsonl").is_file():
            if not resume:
                raise ResumeError(f"{out_dir} already has output; pass --resume or use a new --output-dir")
            self._load(progress)
        else:
            self.chunks.mkdir(parents=True, exist_ok=True)
            self._save()

    def _load(self, progress: Path) -> None:
        if not progress.is_file():
            raise ResumeError(f"{self.out}: scores.jsonl exists without progress.json; refusing to resume")
        state = json.loads(progress.read_text(encoding="utf-8"))
        if state["identity"] != self.identity:
            diff = sorted(k for k in set(state["identity"]) | set(self.identity)
                          if state["identity"].get(k) != self.identity.get(k))
            raise ResumeError(f"{self.out}: run identity differs on {diff}; refusing to resume")
        for c in state["chunks"]:
            path = self.chunks / c["file"]
            if not path.is_file() or _sha(path) != c["sha256"]:
                raise ResumeError(f"{path}: missing or hash differs from progress.json")
        self.done = state["chunks"]

    def _save(self) -> None:
        _atomic_write(self.out / PROGRESS, json.dumps({"identity": self.identity, "chunks": self.done}, indent=2) + "\n")

    @property
    def completed_rows(self) -> int:
        return sum(c["rows"] for c in self.done)

    def remaining(self) -> list[str]:
        return self.row_ids[self.completed_rows:]

    def write_chunk(self, records: Sequence[Mapping[str, Any]]) -> None:
        start = self.completed_rows
        expected = self.row_ids[start:start + len(records)]
        if [r["row_id"] for r in records] != expected:
            raise ResumeError("chunk rows are not the next targets in order")
        name = f"chunk_{len(self.done):05d}.jsonl"
        path = self.chunks / name
        _atomic_write(path, "".join(json.dumps(r) + "\n" for r in records))
        self.done.append({"file": name, "rows": len(records), "first_row": start, "sha256": _sha(path)})
        self._save()

    def finish(self) -> list[dict[str, Any]]:
        records = []
        for c in self.done:
            records += [json.loads(x) for x in (self.chunks / c["file"]).read_text(encoding="utf-8").splitlines() if x]
        if [r["row_id"] for r in records] != self.row_ids:
            raise ResumeError("completed chunks do not cover every target exactly once, in order")
        _atomic_write(self.out / "scores.jsonl", "".join(json.dumps(r) + "\n" for r in records))
        return records


def run_chunked(output: ChunkedOutput, targets: Iterable[Mapping[str, Any]], score_row) -> list[dict[str, Any]]:
    """Score the not-yet-done targets with ``score_row(row) -> record`` and return all records."""
    by_id = {r["row_id"]: r for r in targets}
    pending = output.remaining()
    buf: list[dict[str, Any]] = []
    for rid in pending:
        buf.append(score_row(by_id[rid]))
        if len(buf) == output.chunk_size:
            output.write_chunk(buf)
            buf = []
    if buf:
        output.write_chunk(buf)
    return output.finish()


def preflight_longest(targets: Sequence[Mapping[str, Any]], tokenizer: Any, score_row) -> dict[str, Any]:
    """Score the target with the longest prompt once and discard it, so an out-of-memory error fails at start."""
    if not targets:
        return {"row_id": None}
    longest = max(targets, key=lambda r: len(tokenizer.encode(r["prompt"], add_special_tokens=False)))
    score_row(longest)
    return {"row_id": longest["row_id"],
            "prompt_tokens": len(tokenizer.encode(longest["prompt"], add_special_tokens=False))}
