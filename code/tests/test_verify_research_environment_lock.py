import hashlib
from pathlib import Path

from scripts.verify_research_environment_lock import verify_lock


def record(path: Path) -> dict:
    payload = path.read_bytes()
    return {
        "path": str(path),
        "resolved_path": str(path.resolve()),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_verify_lock_accepts_exact_files_and_rejects_mutation(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    command = tmp_path / "command.txt"
    artifact.write_text("frozen\n", encoding="utf-8")
    command.write_text("run\n", encoding="utf-8")
    payload = {
        "artifacts": [record(artifact)],
        "command_logs": [record(command)],
    }
    assert verify_lock(payload) == []
    artifact.write_text("changed\n", encoding="utf-8")
    errors = verify_lock(payload)
    assert any("size mismatch" in error or "sha256 mismatch" in error for error in errors)


def test_verify_lock_rejects_duplicate_paths(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("frozen\n", encoding="utf-8")
    frozen = record(artifact)
    errors = verify_lock({"artifacts": [frozen], "command_logs": [frozen]})
    assert any("duplicate locked path" in error for error in errors)
