#!/usr/bin/env python3
"""Freeze the software, hardware, model, and evidence inputs for an experiment."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_PACKAGES = (
    "accelerate",
    "bitsandbytes",
    "matplotlib",
    "numpy",
    "pandas",
    "pytest",
    "scipy",
    "seaborn",
    "torch",
    "transformers",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"artifact is not a regular file: {path}")
    return {
        "path": str(path),
        "resolved_path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def package_versions(names: tuple[str, ...] = DEFAULT_PACKAGES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return versions


def command_output(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return {"available": False, "error": f"{type(error).__name__}: {error}"}
    return {
        "available": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def structured_cuda_metadata() -> dict[str, Any]:
    """Capture structured CUDA/GPU fields while preserving raw diagnostics."""
    torch_result = command_output(
        [sys.executable, "-c", "import torch; print(torch.version.cuda); print(torch.cuda.is_available())"]
    )
    smi_result = command_output(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    parsed: dict[str, Any] = {
        "torch_cuda_version": None,
        "torch_cuda_available": None,
        "nvidia_smi": smi_result,
        "gpus": [],
    }
    if torch_result.get("available"):
        lines = [line.strip() for line in torch_result.get("stdout", "").splitlines()]
        if lines:
            parsed["torch_cuda_version"] = lines[0] or None
        if len(lines) > 1:
            parsed["torch_cuda_available"] = lines[1].lower() == "true"
    if smi_result.get("available"):
        for line in smi_result.get("stdout", "").splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 5:
                parsed["gpus"].append(
                    {
                        "name": fields[0],
                        "uuid": fields[1],
                        "driver_version": fields[2],
                        "memory_total_mib": fields[3],
                        "compute_capability": fields[4],
                    }
                )
    return parsed


def build_lock(artifacts: list[Path], command_log: list[Path]) -> dict[str, Any]:
    packages = package_versions()
    return {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "working_directory": os.getcwd(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "libc": platform.libc_ver(),
        },
        "packages": packages,
        "cuda_gpu": structured_cuda_metadata(),
        "artifacts": [artifact_record(path) for path in artifacts],
        "command_logs": [artifact_record(path) for path in command_log],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--requirements-output", required=True)
    parser.add_argument("--artifact", action="append", default=[])
    parser.add_argument(
        "--artifact-dir",
        action="append",
        default=[],
        help="Hash every top-level regular file in a declared artifact directory.",
    )
    parser.add_argument("--command-log", action="append", default=[])
    args = parser.parse_args()

    artifact_paths = [Path(value) for value in args.artifact]
    for value in args.artifact_dir:
        directory = Path(value)
        artifact_paths.extend(sorted(path for path in directory.iterdir() if path.is_file()))

    report = build_lock(
        artifact_paths,
        [Path(value) for value in args.command_log],
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    requirements = Path(args.requirements_output)
    requirements.parent.mkdir(parents=True, exist_ok=True)
    pinned = [
        f"{name}=={version}"
        for name, version in sorted(report["packages"].items())
        if version != "NOT_INSTALLED"
    ]
    requirements.write_text("\n".join(pinned) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "artifact_count": len(report["artifacts"])}, indent=2))


if __name__ == "__main__":
    main()
