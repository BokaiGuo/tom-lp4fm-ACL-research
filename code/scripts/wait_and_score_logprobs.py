#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def gpu_free_mib() -> int:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return min(int(line.strip()) for line in output.splitlines() if line.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wait for enough free GPU memory, then run score_logprobs.py."
    )
    parser.add_argument("--min-free-mib", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=0)
    parser.add_argument("--log", required=True)
    parser.add_argument("score_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.score_args:
        raise SystemExit("Pass score_logprobs.py arguments after --.")
    score_args = args.score_args
    if score_args and score_args[0] == "--":
        score_args = score_args[1:]
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / "scripts" / "score_logprobs.py"), *score_args]
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"wait_and_score command: {' '.join(command)}\n")
        log.flush()
        while True:
            try:
                free = gpu_free_mib()
            except Exception as exc:
                log.write(f"gpu poll failed: {exc}\n")
                free = -1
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

        log.write("starting scorer\n")
        log.flush()
        proc = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(root),
        )
        log.write(f"scorer_exit_code={proc.returncode}\n")
        log.flush()
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
