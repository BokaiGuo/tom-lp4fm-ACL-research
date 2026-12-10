#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


CELLS = [
    ("L1", 1024),
    ("L1", 2048),
    ("L3", 1024),
    ("L3", 2048),
    ("L3-mis-reality", 1024),
    ("L3-mis-reality", 2048),
]


def _safe_info(info: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in info)


def _safe_alpha(alpha: str) -> str:
    return alpha.replace(".", "p")


def _read_pid(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _pid_alive(pid_text: str) -> bool:
    if not pid_text.isdigit():
        return False
    try:
        os.kill(int(pid_text), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _merged_ready(path: Path) -> bool:
    required = [
        "query_binding_steering_overview.csv",
        "query_binding_steering_summary.csv",
        "query_binding_steering_effects.csv",
        "query_binding_probe_direction_metrics.json",
    ]
    return all((path / name).is_file() and (path / name).stat().st_size > 0 for name in required)


def _status_for_dir(path: Path) -> str:
    if (path / "query_binding_steering_effects.csv").exists() and (
        path / "query_binding_probe_direction_metrics.json"
    ).exists():
        return "completed"
    queue_logs = list(path.parent.glob(path.name + ".queue.log"))
    if queue_logs:
        text = queue_logs[0].read_text(encoding="utf-8", errors="replace")
        marker = "wait_and_run_command command:"
        if marker in text:
            text = marker + text.split(marker)[-1]
        if "command_exit_code=0" in text:
            return "completed_log_only"
        if "command_exit_code=" in text:
            return "failed"
        if "Loading checkpoint shards" in text or "train extracted" in text:
            return "running_or_interrupted"
        return "waiting"
    return "not_started"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Stage-5 calibration queue status.")
    parser.add_argument(
        "--base-dir",
        default="runs/stage5_final_token_calibration_20260709",
    )
    parser.add_argument("--alphas", default="0.5,1.0,2.0,4.0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = Path(args.base_dir)
    alphas = [part.strip() for part in args.alphas.split(",") if part.strip()]
    rows = []
    for alpha in alphas:
        alpha_dir = base / f"alpha_{_safe_alpha(alpha)}"
        for info, length in CELLS:
            cell_dir = alpha_dir / f"{_safe_info(info)}_{length}"
            rows.append(
                {
                    "alpha": alpha,
                    "info_level": info,
                    "length": length,
                    "path": str(cell_dir),
                    "status": _status_for_dir(cell_dir),
                }
            )
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    pid_file = base / "run_calibration_chunks.pid"
    finalizer_pid_file = base / "watch_finalize.pid"
    pid = _read_pid(pid_file)
    finalizer_pid = _read_pid(finalizer_pid_file)
    merged_alpha_dirs = [
        f"alpha_{_safe_alpha(alpha)}"
        for alpha in alphas
        if _merged_ready(base / f"alpha_{_safe_alpha(alpha)}" / "merged")
    ]
    report = {
        "base_dir": str(base),
        "total_cells": len(rows),
        "status_counts": counts,
        "completed_cells": sum(1 for row in rows if row["status"].startswith("completed")),
        "pid_file": str(pid_file),
        "pid": pid,
        "runner_alive": _pid_alive(pid),
        "finalizer_pid_file": str(finalizer_pid_file),
        "finalizer_pid": finalizer_pid,
        "finalizer_alive": _pid_alive(finalizer_pid),
        "merged_alpha_dirs": merged_alpha_dirs,
        "n_merged_alpha_dirs": len(merged_alpha_dirs),
        "final_report_exists": (
            Path("results/oral_readiness_pack_20260707/stage5_final_token_random_ensemble_alpha_sweep/stage5_random_ensemble_report.md").exists()
        ),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    for row in rows:
        print(
            f"{row['alpha']},{row['info_level']},{row['length']},{row['status']},{row['path']}"
        )


if __name__ == "__main__":
    main()
