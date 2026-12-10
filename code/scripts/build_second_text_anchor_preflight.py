#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable


DEFAULT_MODELS = [
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-8B-Base",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-9B-base",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mistral-7B-v0.3",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
]


def _cache_root() -> Path:
    import os

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache/huggingface/hub"


def _cache_dir(model: str) -> Path:
    return _cache_root() / ("models--" + model.replace("/", "--"))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _model_size_b(model: str) -> float:
    match = re.search(r"(?i)(\d+(?:\.\d+)?)\s*b", model)
    return float(match.group(1)) if match else 0.0


def _latest_snapshot(model_dir: Path) -> Path | None:
    snapshots = sorted((model_dir / "snapshots").glob("*"))
    snapshots = [path for path in snapshots if path.is_dir()]
    if not snapshots:
        return None
    ref = model_dir / "refs/main"
    if ref.exists():
        ref_text = ref.read_text(encoding="utf-8", errors="replace").strip()
        candidate = model_dir / "snapshots" / ref_text
        if candidate.exists():
            return candidate
    return snapshots[-1]


def _weight_status(snapshot: Path | None, model_dir: Path) -> dict[str, Any]:
    incomplete_blobs = sorted(str(path.name) for path in (model_dir / "blobs").glob("*.incomplete"))
    if snapshot is None:
        return {
            "weights_index_exists": 0,
            "weights_complete": 0,
            "n_weight_files_expected": 0,
            "n_weight_files_present": 0,
            "missing_weight_files": "",
            "incomplete_blobs": ";".join(incomplete_blobs),
            "total_weight_bytes": 0,
        }
    index_path = snapshot / "model.safetensors.index.json"
    if index_path.exists():
        index = _read_json(index_path)
        files = sorted(set(index.get("weight_map", {}).values()))
        missing = [name for name in files if not (snapshot / name).exists()]
        present = [name for name in files if (snapshot / name).exists()]
        total_bytes = 0
        for name in present:
            try:
                total_bytes += (snapshot / name).stat().st_size
            except OSError:
                pass
        return {
            "weights_index_exists": 1,
            "weights_complete": int(not missing and not incomplete_blobs),
            "n_weight_files_expected": len(files),
            "n_weight_files_present": len(present),
            "missing_weight_files": ";".join(missing),
            "incomplete_blobs": ";".join(incomplete_blobs),
            "total_weight_bytes": total_bytes,
        }
    safetensors = sorted(snapshot.glob("*.safetensors"))
    total_bytes = sum(path.stat().st_size for path in safetensors if path.exists())
    return {
        "weights_index_exists": 0,
        "weights_complete": int(bool(safetensors) and not incomplete_blobs),
        "n_weight_files_expected": len(safetensors),
        "n_weight_files_present": len(safetensors),
        "missing_weight_files": "",
        "incomplete_blobs": ";".join(incomplete_blobs),
        "total_weight_bytes": total_bytes,
    }


def _local_config(model: str) -> dict[str, Any]:
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model, local_files_only=True)
        return {
            "local_config_ok": 1,
            "model_type": getattr(cfg, "model_type", ""),
            "architectures": ",".join(getattr(cfg, "architectures", []) or []),
            "hidden_size": getattr(cfg, "hidden_size", ""),
            "num_hidden_layers": getattr(cfg, "num_hidden_layers", ""),
            "config_error": "",
        }
    except Exception as exc:  # noqa: BLE001 - we need the exact local artifact failure.
        message = " ".join(str(exc).split())
        return {
            "local_config_ok": 0,
            "model_type": "",
            "architectures": "",
            "hidden_size": "",
            "num_hidden_layers": "",
            "config_error": f"{type(exc).__name__}: {message[:240]}",
        }


def _row(model: str, reference_model: str) -> dict[str, Any]:
    model_dir = _cache_dir(model)
    snapshot = _latest_snapshot(model_dir)
    config = _local_config(model)
    weights = _weight_status(snapshot, model_dir)
    model_type = str(config.get("model_type", ""))
    architectures = str(config.get("architectures", ""))
    is_text_only = int(
        bool(config.get("local_config_ok"))
        and "vl" not in model_type.lower()
        and "vision" not in architectures.lower()
        and "conditionalgeneration" not in architectures.lower()
    )
    size_b = _model_size_b(model)
    is_high_capacity = int(size_b >= 7.0)
    is_reference = int(model == reference_model)
    runnable = int(
        bool(config.get("local_config_ok"))
        and is_text_only
        and is_high_capacity
        and not is_reference
        and weights["weights_complete"]
    )
    if runnable:
        status = "runnable_second_text_anchor"
    elif is_reference:
        status = "reference_model_excluded"
    elif not model_dir.exists():
        status = "cache_missing"
    elif not config.get("local_config_ok"):
        status = "config_missing_or_unreadable"
    elif not is_text_only:
        status = "not_text_only"
    elif not is_high_capacity:
        status = "below_high_capacity_threshold"
    elif not weights["weights_complete"]:
        status = "artifact_incomplete"
    else:
        status = "blocked"
    return {
        "model": model,
        "cache_dir": str(model_dir),
        "snapshot_dir": str(snapshot or ""),
        "anchor_label": model.lower().replace("/", "_").replace("-", "_").replace(".", "p"),
        "status": status,
        "runnable_second_text_anchor": runnable,
        "is_reference_model": is_reference,
        "is_text_only": is_text_only,
        "model_size_b_from_name": size_b,
        "is_high_capacity": is_high_capacity,
        **config,
        **weights,
    }


def _decision(rows: list[dict[str, Any]], reference_model: str) -> dict[str, Any]:
    runnable = [row for row in rows if int(row["runnable_second_text_anchor"]) == 1]
    incomplete = [row for row in rows if row["status"] == "artifact_incomplete"]
    missing = [row for row in rows if row["status"] in {"cache_missing", "config_missing_or_unreadable"}]
    selected = runnable[0] if runnable else {}
    return {
        "decision": (
            "second_text_anchor_preflight_ready"
            if runnable
            else "second_text_anchor_preflight_blocked_no_complete_text_anchor"
        ),
        "readiness": "runnable_anchor_available" if runnable else "model_artifact_blocked",
        "reference_model": reference_model,
        "selected_anchor_model": selected.get("model", ""),
        "selected_anchor_label": selected.get("anchor_label", ""),
        "n_candidates": len(rows),
        "n_runnable": len(runnable),
        "artifact_incomplete_models": [row["model"] for row in incomplete],
        "missing_or_unreadable_models": [row["model"] for row in missing],
        "allowed_now": (
            "Run the Stage-33 high-capacity anchor only for a text-only >=7B non-reference "
            "model with local config and complete safetensors."
        ),
        "forbidden_now": (
            "Do not treat missing shards, .incomplete blobs, VL decoders, smaller scales, "
            "or the original Qwen2.5-7B reference as a clean second text-only anchor."
        ),
        "next_action": (
            "Queue or run the selected anchor under unchanged Stage-33 gates."
            if runnable
            else "Complete or mount a second text-only high-capacity model artifact, then rerun this preflight."
        ),
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Second Text-Only High-Capacity Anchor Preflight",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Reference model: `{decision['reference_model']}`",
        f"- Runnable anchors: `{decision['n_runnable']}`",
        f"- Selected anchor: `{decision['selected_anchor_model'] or 'none'}`",
        "",
        "## Candidate Matrix",
        "",
        "| model | status | text-only | high-capacity | complete weights | missing weights | incomplete blobs |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {model} | `{status}` | {is_text_only} | {is_high_capacity} | "
            "{weights_complete} | {missing_weight_files} | {incomplete_blobs} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
            "## Next Action",
            "",
            decision["next_action"],
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit local candidates for a second text-only high-capacity anchor.")
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/second_text_anchor_preflight",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [_row(model, args.reference_model) for model in args.models]
    decision = _decision(rows, args.reference_model)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "second_text_anchor_candidates.csv", rows)
    _write_json(output_dir / "second_text_anchor_preflight_decision.json", decision)
    _write_text(output_dir / "second_text_anchor_preflight.md", _markdown(decision, rows))
    print(f"wrote second text anchor preflight to {output_dir}")
    if decision["decision"] != "second_text_anchor_preflight_ready":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
