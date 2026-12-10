#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_query_binding_steering import (  # noqa: E402
    _intervention_overview,
    _summary,
    _write_csv,
)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _discover_dirs(inputs: list[str]) -> list[Path]:
    dirs: list[Path] = []
    for item in inputs:
        matches = sorted(Path().glob(item)) if any(ch in item for ch in "*?[") else [Path(item)]
        dirs.extend(matches)
    unique: list[Path] = []
    seen = set()
    for path in dirs:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def _validate_probe_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if not metrics:
        raise ValueError("No probe metrics found.")
    first = dict(metrics[0])
    comparable_keys = [
        "model",
        "layer",
        "readout_key",
        "alpha",
        "interventions",
        "direction_unit_sha256",
    ]
    for metric in metrics[1:]:
        for key in comparable_keys:
            if key not in metric and key not in first:
                continue
            if metric.get(key) != first.get(key):
                raise ValueError(f"Chunk metric mismatch for {key}: {metric.get(key)} != {first.get(key)}")
        first_random_seeds = sorted(str(seed) for seed in first.get("random_direction_seeds", []))
        metric_random_seeds = sorted(str(seed) for seed in metric.get("random_direction_seeds", []))
        if metric_random_seeds != first_random_seeds:
            raise ValueError(
                "Chunk random direction seed set differs: "
                f"{metric_random_seeds} != {first_random_seeds}"
            )
        first_random_by_seed = first.get("random_direction_unit_sha256_by_seed")
        metric_random_by_seed = metric.get("random_direction_unit_sha256_by_seed")
        if first_random_by_seed is not None or metric_random_by_seed is not None:
            if metric_random_by_seed != first_random_by_seed:
                raise ValueError("Chunk random direction hashes differ by seed.")
        elif metric.get("random_direction_unit_sha256") != first.get("random_direction_unit_sha256"):
            raise ValueError("Chunk random direction hash differs.")
        if metric.get("probe") != first.get("probe"):
            raise ValueError("Chunk probe metrics differ; do not merge incompatible directions.")
        if metric.get("shuffled_label_control") != first.get("shuffled_label_control"):
            raise ValueError("Chunk shuffled-label metrics differ.")
    first["random_direction_seeds"] = [
        int(seed) if str(seed).isdigit() else seed
        for seed in sorted(str(seed) for seed in first.get("random_direction_seeds", []))
    ]
    if first["random_direction_seeds"]:
        first["random_direction_seed"] = first["random_direction_seeds"][0]
    first["n_hard"] = sum(int(metric.get("n_hard", 0)) for metric in metrics)
    return first


def _cell_key(row: dict[str, Any]) -> tuple[str, str, int, str]:
    return (
        str(row["pressure_type"]),
        str(row["info_level"]),
        int(row["context_target_tokens"]),
        str(row["intervention"]),
    )


def _write_manifest(path: Path, chunk_dirs: list[Path], rows: list[dict[str, Any]]) -> None:
    cells = sorted({_cell_key(row) for row in rows})
    manifest = {
        "chunk_dirs": [str(path) for path in chunk_dirs],
        "n_chunks": len(chunk_dirs),
        "n_effect_rows": len(rows),
        "cells": [
            {
                "pressure_type": pressure,
                "info_level": info,
                "context_target_tokens": length,
                "intervention": intervention,
            }
            for pressure, info, length, intervention in cells
        ],
    }
    _write_json(path, manifest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Stage-5 steering chunk outputs.")
    parser.add_argument("--chunk-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    chunk_dirs = _discover_dirs(args.chunk_dirs)
    if not chunk_dirs:
        raise SystemExit("No chunk directories matched.")

    effects: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    missing: list[str] = []
    for chunk_dir in chunk_dirs:
        effects_path = chunk_dir / "query_binding_steering_effects.csv"
        metrics_path = chunk_dir / "query_binding_probe_direction_metrics.json"
        if not effects_path.exists() or not metrics_path.exists():
            missing.append(str(chunk_dir))
            continue
        effects.extend(_read_csv(effects_path))
        metrics.append(_read_json(metrics_path))
    if missing:
        raise SystemExit("Missing completed chunk outputs:\n" + "\n".join(missing))
    if not effects:
        raise SystemExit("No effect rows found.")

    merged_metrics = _validate_probe_metrics(metrics)
    summary = _summary(effects)
    overview = _intervention_overview(summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "query_binding_probe_direction_metrics.json", merged_metrics)
    _write_csv(output_dir / "query_binding_steering_effects.csv", effects)
    _write_csv(output_dir / "query_binding_steering_summary.csv", summary)
    _write_csv(output_dir / "query_binding_steering_overview.csv", overview)
    _write_manifest(output_dir / "stage5_chunk_merge_manifest.json", chunk_dirs, effects)
    print(f"merged {len(effects)} Stage-5 effect rows from {len(chunk_dirs)} chunks into {output_dir}")


if __name__ == "__main__":
    main()
