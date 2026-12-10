#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


OUT_DIR = Path("results/oral_readiness_pack_20260707/high_capacity_anchor_queue_status")
PROTO_DIR = Path("results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol")

DEEPSEEK_RUN_DIR = Path("runs/download_second_text_anchor_deepseek_hf_mirror_curl_20260713_115406")
DEEPSEEK_STAGE33_DIR = Path("runs/stage33_high_capacity_anchor_deepseek_hf_mirror_curl_20260713_115406")
DEEPSEEK_SNAPSHOT = Path(
    "/home/gbk/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/"
    "snapshots/916b56a44061fd5cd7d6a8fb632557ed4f724f60"
)
DEEPSEEK_SHARD = "model-00001-of-000002.safetensors"

QWEN25_RUN_DIR = Path("runs/download_second_text_anchor_qwen25_7b_base_after_qwen3_20260713")
QWEN25_STAGE33_DIR = Path("runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713")
QWEN25_SNAPSHOT = Path(
    "/home/gbk/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B/"
    "snapshots/d149729398750b98c0af14eb82c78cfe92750796"
)

QWEN3_RUN_DIR = Path("runs/download_second_text_anchor_qwen3_8b_offload_after_qwen25_20260713")
QWEN3_STAGE33_DIR = Path("runs/stage33_high_capacity_anchor_qwen3_8b_offload_after_qwen25_20260713")
QWEN3_LOG = Path("runs/qwen3_8b_offload_after_qwen25_queue_20260713.log")
QWEN3_SNAPSHOT = Path(
    "/home/gbk/.cache/huggingface/hub/models--Qwen--Qwen3-8B/"
    "snapshots/b968826d9c46dd6066d109eabc6255188de91218"
)

MORE_EXPERIMENTS_PID = Path("runs/high_capacity_more_experiments_after_download_20260713.pid")
MORE_EXPERIMENTS_LOG = Path("runs/high_capacity_more_experiments_after_download_20260713.log")
QWEN25_FUNCTIONAL_PID = Path("runs/qwen25_base_functional_after_stage33_20260718.pid")
QWEN25_FUNCTIONAL_LOG = Path("runs/qwen25_base_functional_after_stage33_20260718.log")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _read_pid(path: Path) -> str:
    return _read_text(path).strip()


def _pid_info(pid_text: str) -> dict[str, str]:
    if not pid_text.isdigit():
        return {"pid": pid_text, "pid_alive": "0", "process_state": "", "cmdline": ""}
    pid = int(pid_text)
    proc = Path("/proc") / str(pid)
    if not proc.exists():
        return {"pid": pid_text, "pid_alive": "0", "process_state": "exited", "cmdline": ""}
    stat = _read_text(proc / "stat")
    state = ""
    if stat:
        parts = stat.split()
        if len(parts) >= 3:
            state = parts[2]
    cmdline = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
        "utf-8", errors="replace"
    ).strip()
    return {"pid": pid_text, "pid_alive": "1", "process_state": state, "cmdline": cmdline}


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _content_length_from_headers(path: Path) -> int:
    text = _read_text(path)
    values = re.findall(r"(?im)^content-length:\s*(\d+)\s*$", text)
    return int(values[-1]) if values else 0


def _audit_status(
    stage33_dir: Path,
    *,
    anchor_model: str = "",
    extra_decision_paths: list[Path] | None = None,
) -> str:
    decision_paths = [
        stage33_dir / "audit/stage33_high_capacity_anchor_decision.json",
        stage33_dir / "stage33_high_capacity_anchor_decision.json",
        stage33_dir / "stage20_readout_subspace_decision.json",
    ]
    if extra_decision_paths:
        decision_paths.extend(extra_decision_paths)
    for path in decision_paths:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return "audit_file_unreadable"
            if anchor_model and data.get("anchor_model") and data.get("anchor_model") != anchor_model:
                continue
            run_dirs = {str(item) for item in data.get("run_dirs", [])}
            if run_dirs and str(stage33_dir) not in run_dirs:
                continue
            return str(data.get("decision") or data.get("readiness") or "audit_ready")
    if (stage33_dir / "stage20_readout_subspace_effects.csv").exists():
        return "effects_ready_audit_pending"
    if (stage33_dir / "stage20_readout_subspace_effects.partial.csv").exists():
        return "stage20_running_partial_effects"
    return "not_started"


def _shard_status(
    snapshot: Path,
    filename: str,
    expected_bytes: int,
) -> tuple[str, int, int, float]:
    final_path = snapshot / filename
    part_path = snapshot / f"{filename}.part"
    final_bytes = _size(final_path)
    part_bytes = _size(part_path)
    denom = expected_bytes or max(final_bytes, part_bytes, 1)
    progress = min(max(final_bytes or part_bytes, 0) / denom, 1.0)
    if expected_bytes and final_bytes == expected_bytes:
        return "artifact_complete", final_bytes, part_bytes, progress
    if part_bytes:
        return "partial_artifact", final_bytes, part_bytes, progress
    if final_bytes:
        return "artifact_wrong_size", final_bytes, part_bytes, progress
    return "missing_artifact", final_bytes, part_bytes, progress


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _snapshot_file_status(snapshot: Path) -> tuple[str, int, int]:
    part_files = sorted(snapshot.glob("*.safetensors.part"))
    final_files = sorted(snapshot.glob("*.safetensors"))
    index_path = snapshot / "model.safetensors.index.json"
    if not index_path.exists():
        status = "metadata_missing"
    else:
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            expected_shards = set(index.get("weight_map", {}).values())
        except json.JSONDecodeError:
            expected_shards = set()
        final_names = {path.name for path in final_files}
        if expected_shards and expected_shards.issubset(final_names):
            status = "artifact_files_present"
        elif part_files:
            status = "partial_or_downloading"
        elif final_files:
            status = "partial_final_files_present"
        else:
            status = "missing_artifact"
    return status, sum(_size(path) for path in final_files), sum(_size(path) for path in part_files)


def _deepseek_row() -> dict[str, Any]:
    expected = _content_length_from_headers(DEEPSEEK_RUN_DIR / "head_headers.txt") or 8606596466
    artifact_status, final_bytes, part_bytes, progress = _shard_status(
        DEEPSEEK_SNAPSHOT, DEEPSEEK_SHARD, expected
    )
    pid_info = _pid_info(_read_pid(DEEPSEEK_RUN_DIR / "repair_resume.pid"))
    audit = _audit_status(
        DEEPSEEK_STAGE33_DIR,
        anchor_model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        extra_decision_paths=[PROTO_DIR / "stage33_high_capacity_anchor_decision.json"],
    )
    if artifact_status == "artifact_complete" and audit == "stage20_running_partial_effects":
        status = "stage33_running"
    elif artifact_status == "artifact_complete" and audit != "not_started":
        status = f"artifact_complete_{audit}"
    elif pid_info["pid_alive"] == "1":
        status = "background_resuming_download_or_stage33"
    else:
        status = artifact_status
    if audit == "stage33_high_capacity_anchor_not_replicated":
        allowed_claim = (
            "validated clean text-only high-capacity anchor negative for the audited named rows"
        )
        blocked_claim = (
            "do not claim all text-only 7B anchors fail or that the Qwen2.5-7B named geometry is invalid"
        )
        next_action = "continue Qwen2.5 base and Qwen3 fallback queues as narrower additional anchor tests"
    elif audit.startswith("stage33_high_capacity_anchor_replicated"):
        allowed_claim = "validated second-anchor replication only for gate-passed named rows"
        blocked_claim = "do not claim broad model-family transfer or internal belief control"
        next_action = "update claim ladder from the completed Stage-33 audit and keep row scope explicit"
    elif audit == "stage20_running_partial_effects":
        allowed_claim = "queue/running status only until audit completes"
        blocked_claim = "do not claim second-anchor replication or negative transfer from partial rows"
        next_action = "let repair queue finish; audit Stage-33 when complete"
    else:
        allowed_claim = "queued artifact repair and Stage-33 gate only until audit completes"
        blocked_claim = "do not claim second-anchor replication or negative transfer from partial download"
        next_action = "let repair queue finish; audit Stage-33 when complete"
    return {
        "queue": "deepseek_text_anchor",
        "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "role": "primary clean second text-only >=7B anchor",
        "status": status,
        "artifact_status": artifact_status,
        "expected_bytes": expected,
        "final_bytes": final_bytes,
        "part_bytes": part_bytes,
        "progress_fraction": f"{progress:.6f}",
        "stage33_status": audit,
        "run_dir": str(DEEPSEEK_RUN_DIR),
        "stage33_run_dir": str(DEEPSEEK_STAGE33_DIR),
        **pid_info,
        "allowed_claim": allowed_claim,
        "blocked_claim": blocked_claim,
        "next_action": next_action,
    }


def _qwen25_row() -> dict[str, Any]:
    pid_info = _pid_info(_read_pid(QWEN25_RUN_DIR / "queue.pid"))
    artifact_status, final_bytes, part_bytes = _snapshot_file_status(QWEN25_SNAPSHOT)
    audit = _audit_status(
        QWEN25_STAGE33_DIR,
        anchor_model="Qwen/Qwen2.5-7B",
        extra_decision_paths=[PROTO_DIR / "stage33_high_capacity_anchor_decision.json"],
    )
    if artifact_status == "artifact_files_present" and audit != "not_started":
        status = f"artifact_complete_{audit}"
    elif pid_info.get("process_state") == "T":
        status = "paused_waiting_for_deepseek"
    elif pid_info["pid_alive"] == "1":
        status = "running_or_waiting"
    elif part_bytes:
        status = "partial_failed_or_stopped"
    else:
        status = "not_running"
    if audit == "stage33_high_capacity_anchor_not_replicated":
        allowed_claim = "validated Qwen2.5-base high-capacity anchor negative for the audited named rows"
        blocked_claim = "do not claim all 7B text-only anchors fail or invalidate the Qwen2.5-7B-Instruct positive"
        next_action = "standard Stage-33 complete; use the functional diagnostic row for layer-misalignment boundary"
    elif audit.startswith("stage33_high_capacity_anchor_replicated"):
        allowed_claim = "validated Qwen2.5-base anchor replication only for gate-passed named rows"
        blocked_claim = "do not claim broad model-family transfer or internal belief control"
        next_action = "update the claim ladder only for the gate-passed rows"
    elif artifact_status == "artifact_files_present":
        allowed_claim = "artifact complete; Stage-33 evidence pending"
        blocked_claim = "do not treat artifact completion as transfer evidence"
        next_action = "run or resume standard Stage-33"
    else:
        allowed_claim = "fallback queue state only"
        blocked_claim = "do not treat same-family base download status as transfer evidence"
        next_action = "complete artifact before any Stage-33 claim"
    return {
        "queue": "qwen25_7b_base_fallback",
        "model": "Qwen/Qwen2.5-7B",
        "role": "same-family base fallback after Qwen3",
        "status": status,
        "artifact_status": artifact_status,
        "expected_bytes": "",
        "final_bytes": final_bytes,
        "part_bytes": part_bytes,
        "progress_fraction": "",
        "stage33_status": audit,
        "run_dir": str(QWEN25_RUN_DIR),
        "stage33_run_dir": str(QWEN25_STAGE33_DIR),
        **pid_info,
        "allowed_claim": allowed_claim,
        "blocked_claim": blocked_claim,
        "next_action": next_action,
    }


def _qwen3_row() -> dict[str, Any]:
    pid = ""
    for line in _read_text(QWEN3_LOG).splitlines():
        if line.startswith("waiting_for_pid="):
            break
    pid_info = _pid_info(pid)
    # The Qwen3 queue was launched directly with nohup, so discover the live process by log name.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        cmd = _read_text(proc / "cmdline").replace("\x00", " ")
        if "queue_qwen3_8b_offload_after_pid.sh" in cmd:
            pid_info = _pid_info(proc.name)
            break
    artifact_status, final_bytes, part_bytes = _snapshot_file_status(QWEN3_SNAPSHOT)
    audit = _audit_status(
        QWEN3_STAGE33_DIR,
        anchor_model="Qwen/Qwen3-8B",
        extra_decision_paths=[PROTO_DIR / "stage33_high_capacity_anchor_decision.json"],
    )
    qwen3_functional_decision = (
        PROTO_DIR
        / "stage25_qwen3_8b_functional_layer_sweep/"
        "stage25_functional_answer_simplex_model_family_decision.json"
    )
    if pid_info["pid_alive"] == "1":
        status = "running_or_downloading" if part_bytes else "waiting_or_initializing"
    elif artifact_status == "artifact_files_present" and audit != "not_started":
        status = f"artifact_complete_{audit}"
    elif part_bytes:
        status = "partial_failed_or_stopped"
    elif artifact_status == "artifact_files_present":
        status = "artifact_present_waiting_or_stage33"
    else:
        status = "not_running"
    return {
        "queue": "qwen3_8b_offload_fallback",
        "model": "Qwen/Qwen3-8B",
        "role": "next-generation Qwen offload fallback",
        "status": status,
        "artifact_status": artifact_status,
        "expected_bytes": "",
        "final_bytes": final_bytes,
        "part_bytes": part_bytes,
        "progress_fraction": "",
        "stage33_status": audit,
        "run_dir": str(QWEN3_RUN_DIR),
        "stage33_run_dir": str(QWEN3_STAGE33_DIR),
        **pid_info,
        "allowed_claim": "offload queue ready, no evidence yet",
        "blocked_claim": "do not claim Qwen3 transfer before artifact completion and Stage-33 audit",
        "next_action": (
            "standard Stage-33 and functional diagnostic complete"
            if qwen3_functional_decision.exists()
            else "run or resume the Qwen3 functional-layer diagnostic"
        ),
    }


def _monitor_row() -> dict[str, Any]:
    pid_info = _pid_info(_read_pid(MORE_EXPERIMENTS_PID))
    qwen3_functional_decision = (
        PROTO_DIR
        / "stage25_qwen3_8b_functional_layer_sweep/"
        "stage25_functional_answer_simplex_model_family_decision.json"
    )
    qwen25_functional_decision = (
        PROTO_DIR
        / "stage25_qwen25_7b_base_functional_layer_sweep/"
        "stage25_functional_answer_simplex_model_family_decision.json"
    )
    qwen3_audit = _audit_status(QWEN3_STAGE33_DIR, anchor_model="Qwen/Qwen3-8B")
    qwen25_audit = _audit_status(QWEN25_STAGE33_DIR, anchor_model="Qwen/Qwen2.5-7B")
    all_done = (
        qwen3_audit != "not_started"
        and qwen25_audit != "not_started"
        and qwen3_functional_decision.exists()
        and qwen25_functional_decision.exists()
    )
    if pid_info["pid_alive"] == "1":
        status = "active"
        next_action = "let cascade continue"
    elif all_done:
        status = "complete"
        next_action = "no action; Qwen3 and Qwen2.5-base standard plus functional diagnostics are complete"
    else:
        status = "not_running"
        next_action = "restart cascade if any expected Qwen3/Qwen2.5-base audit is missing"
    return {
        "queue": "high_capacity_more_experiments_cascade",
        "model": "",
        "role": "run post-download Qwen3/Qwen2.5-base functional diagnostics sequentially",
        "status": status,
        "artifact_status": "",
        "expected_bytes": "",
        "final_bytes": "",
        "part_bytes": "",
        "progress_fraction": "",
        "stage33_status": "",
        "run_dir": str(MORE_EXPERIMENTS_LOG),
        "stage33_run_dir": "",
        **pid_info,
        "allowed_claim": "queue coordination only",
        "blocked_claim": "not experiment evidence",
        "next_action": next_action,
    }


def _qwen25_functional_row() -> dict[str, Any]:
    pid_info = _pid_info(_read_pid(QWEN25_FUNCTIONAL_PID))
    decision_path = (
        PROTO_DIR
        / "stage25_qwen25_7b_base_functional_layer_sweep/"
        "stage25_functional_answer_simplex_model_family_decision.json"
    )
    if decision_path.exists():
        stage_status = "stage25_functional_diagnostic_complete"
        next_action = "no action; Qwen2.5-base functional-layer diagnostic is complete"
    elif pid_info["pid_alive"] == "1":
        stage_status = "waiting_or_running"
        next_action = "let functional-layer diagnostic continue"
    else:
        stage_status = "not_running"
        next_action = "start functional-layer diagnostic if the Stage-33 decision exists"
    return {
        "queue": "qwen25_base_functional_after_stage33",
        "model": "Qwen/Qwen2.5-7B",
        "role": "run Qwen2.5-base functional-layer diagnostic after standard Stage-33",
        "status": stage_status,
        "artifact_status": "",
        "expected_bytes": "",
        "final_bytes": "",
        "part_bytes": "",
        "progress_fraction": "",
        "stage33_status": _audit_status(
            QWEN25_STAGE33_DIR,
            anchor_model="Qwen/Qwen2.5-7B",
            extra_decision_paths=[PROTO_DIR / "stage33_high_capacity_anchor_decision.json"],
        ),
        "run_dir": str(QWEN25_FUNCTIONAL_LOG),
        "stage33_run_dir": str(QWEN25_STAGE33_DIR),
        **pid_info,
        "allowed_claim": "queue coordination only until Stage-25 audit completes",
        "blocked_claim": "not model evidence before standard Stage-33 and Stage-25 audits exist",
        "next_action": next_action,
    }


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# High-Capacity Anchor Queue Status",
        "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        "- Purpose: separate background queue/artifact state from scientific evidence.",
        "",
        "| queue | model | status | artifact | part bytes | final bytes | progress | stage33 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {queue} | `{model}` | `{status}` | `{artifact_status}` | {part_bytes} | {final_bytes} | {progress_fraction} | `{stage33_status}` |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "These rows are queue and artifact status, not model-behavior evidence. DeepSeek is the first completed clean text-only >=7B anchor and supports only a negative second-anchor boundary. Qwen3/Qwen2.5-base rows become scientific evidence only after their complete local artifacts run through the unchanged Stage-33 answer-simplex audit. The queued Stage-25 functional diagnostics are secondary boundary tests for layer-misalignment explanations, not broad-transfer promotion by themselves.",
            "",
            "## Next Actions",
            "",
        ]
    )
    for row in rows:
        lines.append(f"- `{row['queue']}`: {row['next_action']}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    rows = [_deepseek_row(), _qwen25_row(), _qwen3_row(), _monitor_row(), _qwen25_functional_row()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "high_capacity_anchor_queue_status.csv", rows)
    (OUT_DIR / "high_capacity_anchor_queue_status.md").write_text(
        _markdown(rows), encoding="utf-8"
    )
    (OUT_DIR / "high_capacity_anchor_queue_status.json").write_text(
        json.dumps({"rows": rows}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote high-capacity anchor queue status to {OUT_DIR}")


if __name__ == "__main__":
    main()
