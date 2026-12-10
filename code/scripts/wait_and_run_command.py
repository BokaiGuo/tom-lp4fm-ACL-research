#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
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
        description="Wait for enough free GPU memory, then run an arbitrary command."
    )
    parser.add_argument("--min-free-mib", type=int, default=14500)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=0)
    parser.add_argument("--log", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("Provide a command after --.")

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("wait_and_run_command command: " + " ".join(command) + "\n")
        log.flush()
        while True:
            free = _free_gpu_mib()
            elapsed = int(time.time() - start)
            log.write(f"elapsed={elapsed}s free_mib={free}\n")
            log.flush()
            if free >= args.min_free_mib:
                break
            if args.timeout_seconds and elapsed >= args.timeout_seconds:
                raise SystemExit(
                    f"Timed out waiting for {args.min_free_mib} MiB free GPU memory."
                )
            time.sleep(args.poll_seconds)
        process = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        log.write(f"command_exit_code={process.returncode}\n")
        log.flush()
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
