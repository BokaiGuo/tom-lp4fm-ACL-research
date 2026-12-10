#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def _free_gpu_mib() -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    if not values:
        raise RuntimeError("nvidia-smi returned no GPU memory values.")
    return max(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wait for GPU memory, then run run_role_coded_probe.py."
    )
    parser.add_argument("--min-free-mib", type=int, default=14500)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--log", required=True)
    parser.add_argument("probe_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.probe_args and args.probe_args[0] == "--":
        args.probe_args = args.probe_args[1:]
    if not args.probe_args:
        raise SystemExit("Provide run_role_coded_probe.py arguments after --.")
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_role_coded_probe.py"),
        *args.probe_args,
    ]
    start = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("wait_and_run_probe command: " + " ".join(command) + "\n")
        log.flush()
        while True:
            free = _free_gpu_mib()
            elapsed = int(time.time() - start)
            log.write(f"elapsed={elapsed}s free_mib={free}\n")
            log.flush()
            if free >= args.min_free_mib:
                break
            time.sleep(args.poll_seconds)
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
