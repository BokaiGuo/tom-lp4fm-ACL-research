"""GPU-exclusivity check for ACL-2027 runners.

Authorized runs size their GPU share from free memory at load time, so another
job on the card changes layer placement and can cause out-of-memory errors in
either job. ``other_gpu_users`` lists compute processes other than this one
holding more than ``threshold_mib``; small resident processes (a desktop
daemon) are ignored. ``require_exclusive`` raises when any remain.
"""
from __future__ import annotations

import os
import subprocess
from typing import Any

THRESHOLD_MIB = 512


def other_gpu_users(threshold_mib: int = THRESHOLD_MIB) -> list[dict[str, Any]]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return [{"pid": None, "used_mib": None, "cmd": f"nvidia-smi unavailable: {exc}"}]
    users = []
    for line in out.strip().splitlines():
        pid_s, mem_s = (x.strip() for x in line.split(","))
        pid, mem = int(pid_s), int(mem_s)
        if pid == os.getpid() or mem <= threshold_mib:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            cmd = "?"
        users.append({"pid": pid, "used_mib": mem, "cmd": cmd[:200]})
    return users


def require_exclusive(error_type: type[Exception], threshold_mib: int = THRESHOLD_MIB) -> list[dict[str, Any]]:
    users = other_gpu_users(threshold_mib)
    if users:
        listing = "; ".join(f"pid {u['pid']} {u['used_mib']} MiB: {u['cmd']}" for u in users)
        raise error_type(f"GPU is in use by other processes ({listing}); authorized runs need the GPU to themselves")
    return users
