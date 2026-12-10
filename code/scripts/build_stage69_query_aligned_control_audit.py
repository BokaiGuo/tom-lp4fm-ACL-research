#!/usr/bin/env python3
"""Audit query-aligned controls against paired source-conflict prompts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
MODEL_LABELS = ("Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct")
COLORS = {MODEL_LABELS[0]: "#0072B2", MODEL_LABELS[1]: "#D55E00"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "tom-stage69-query-aligned-control",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def classify(row: dict[str, str]) -> dict[str, Any]:
    scores = {role: float(row[f"{role}_logprob"]) for role in ROLES}
    binary = scores["queried_belief"] > scores["reality"]
    typed = scores["queried_belief"] > max(
        value for role, value in scores.items() if role != "queried_belief"
    )
    return {
        "binary": int(binary),
        "typed": int(typed),
        "hidden": int(binary and not typed),
    }


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def sign_flip_p(values: np.ndarray, rng: np.random.Generator, n: int) -> float:
    observed = float(values.mean())
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n, len(values)))
    null = (signs * values).mean(axis=1)
    return float((np.count_nonzero(null >= observed) + 1) / (n + 1))


def holm_two(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    first, second = ordered
    return {
        first: min(1.0, 2 * p_values[first]),
        second: max(min(1.0, 2 * p_values[first]), p_values[second]),
    }


def scope_decision_from_gates(
    aligned_passes: tuple[bool, bool],
    amplification_passes: tuple[bool, bool],
) -> str:
    """Apply the frozen Stage 69 two-checkpoint decision interpretation."""
    if all(aligned_passes):
        return "aligned_gap_replication_both_checkpoints"
    if any(aligned_passes):
        return "aligned_gap_checkpoint_specific"
    if all(amplification_passes):
        return "measurement_gap_conflict_contingent_both_checkpoints"
    if any(amplification_passes):
        return "conflict_amplification_checkpoint_specific"
    return "no_replicated_aligned_gap_or_conflict_amplification"


def save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(suffix) for suffix in (".pdf", ".svg", ".png")]
    fig.savefig(
        paths[0], bbox_inches="tight", pad_inches=0.025,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.025, metadata={"Date": None})
    fig.savefig(
        paths[2], dpi=400, bbox_inches="tight", pad_inches=0.025,
        metadata={"Software": "ToM Stage 69 query-aligned control"},
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-decision", required=True)
    parser.add_argument("--qwen-aligned", required=True)
    parser.add_argument("--qwen-conflict", required=True)
    parser.add_argument("--llama-aligned", required=True)
    parser.add_argument("--llama-conflict", required=True)
    parser.add_argument("--qwen-model", required=True)
    parser.add_argument("--llama-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    output = Path(args.output_dir)
    if "paper" in output.parts:
        raise ValueError("research-only audit must not write into a manuscript directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    manifest_decision_path = Path(args.manifest_decision)
    manifest_rows = read_jsonl(manifest_path)
    manifest = {str(row["stimulus_id"]): row for row in manifest_rows}
    conflict_for_aligned = {
        str(row["stimulus_id"]): str(row["conflict_stimulus_id"])
        for row in manifest_rows
    }
    manifest_decision = json.loads(manifest_decision_path.read_text(encoding="utf-8"))

    specs = (
        (
            MODEL_LABELS[0], Path(args.qwen_aligned), Path(args.qwen_conflict),
            args.qwen_model,
        ),
        (
            MODEL_LABELS[1], Path(args.llama_aligned), Path(args.llama_conflict),
            args.llama_model,
        ),
    )
    rng = np.random.default_rng(6901)
    summary_rows: list[dict[str, Any]] = []
    strata_rows: list[dict[str, Any]] = []
    structural_checks: list[bool] = []
    p_values: dict[str, float] = {}
    input_paths = [manifest_path, manifest_decision_path]

    for model_label, aligned_path, conflict_path, expected_model in specs:
        aligned_rows = read_csv(aligned_path)
        conflict_rows = read_csv(conflict_path)
        input_paths.extend([aligned_path, conflict_path])
        aligned_by_id = {row["stimulus_id"]: row for row in aligned_rows}
        conflict_by_id = {row["stimulus_id"]: row for row in conflict_rows}
        aligned_unique = len(aligned_by_id) == len(aligned_rows)
        conflict_unique = len(conflict_by_id) == len(conflict_rows)
        ids_align = set(aligned_by_id) == set(manifest)
        paired_ids_align = ids_align and {
            conflict_for_aligned[stimulus_id] for stimulus_id in aligned_by_id
        } == set(conflict_by_id)
        hashes_align = ids_align and all(
            aligned_by_id[stimulus_id]["prompt_sha256"]
            == prompt_hash(str(manifest[stimulus_id]["prompt"]))
            for stimulus_id in aligned_by_id
        )
        model_identity = (
            {row["model"] for row in aligned_rows} == {expected_model}
            and {row["model"] for row in conflict_rows} == {expected_model}
        )
        finite = all(
            math.isfinite(float(row[f"{role}_logprob"]))
            for row in (*aligned_rows, *conflict_rows)
            for role in ROLES
        )
        structural_checks.append(
            len(aligned_rows) == 11520
            and len(conflict_rows) == 11520
            and aligned_unique
            and conflict_unique
            and ids_align
            and paired_ids_align
            and hashes_align
            and model_identity
            and finite
        )

        aligned_metrics = {
            stimulus_id: classify(row) for stimulus_id, row in aligned_by_id.items()
        }
        conflict_metrics = {
            stimulus_id: classify(row) for stimulus_id, row in conflict_by_id.items()
        }
        by_world: dict[str, list[str]] = defaultdict(list)
        for stimulus_id, row in manifest.items():
            by_world[str(row["crossed_item_id"])].append(stimulus_id)
        world_aligned = []
        world_conflict = []
        world_delta = []
        for world in sorted(by_world):
            ids = by_world[world]
            aligned_rate = float(np.mean([aligned_metrics[item]["hidden"] for item in ids]))
            conflict_rate = float(
                np.mean(
                    [
                        conflict_metrics[conflict_for_aligned[item]]["hidden"]
                        for item in ids
                    ]
                )
            )
            world_aligned.append(aligned_rate)
            world_conflict.append(conflict_rate)
            world_delta.append(conflict_rate - aligned_rate)
        aligned_values = np.asarray(world_aligned)
        conflict_values = np.asarray(world_conflict)
        delta_values = np.asarray(world_delta)
        aligned_ci = bootstrap(aligned_values, rng, args.bootstrap_samples)
        conflict_ci = bootstrap(conflict_values, rng, args.bootstrap_samples)
        delta_ci = bootstrap(delta_values, rng, args.bootstrap_samples)
        p_value = sign_flip_p(delta_values, rng, args.permutation_samples)
        p_values[model_label] = p_value

        aligned_binary = float(np.mean([value["binary"] for value in aligned_metrics.values()]))
        aligned_typed = float(np.mean([value["typed"] for value in aligned_metrics.values()]))
        summary_rows.append(
            {
                "model": model_label,
                "n_rows": len(aligned_rows),
                "n_worlds": len(by_world),
                "aligned_binary_correct_rate": aligned_binary,
                "aligned_typed_correct_rate": aligned_typed,
                "aligned_hidden_wrong_source_rate": float(aligned_values.mean()),
                "aligned_hidden_ci_low": aligned_ci[0],
                "aligned_hidden_ci_high": aligned_ci[1],
                "conflict_hidden_wrong_source_rate": float(conflict_values.mean()),
                "conflict_hidden_ci_low": conflict_ci[0],
                "conflict_hidden_ci_high": conflict_ci[1],
                "conflict_minus_aligned_hidden_rate": float(delta_values.mean()),
                "delta_ci_low": delta_ci[0],
                "delta_ci_high": delta_ci[1],
                "directional_sign_flip_p": p_value,
                "holm_adjusted_p": "",
                "aligned_gap_pass": int(aligned_ci[0] > 0),
                "conflict_amplification_pass": "",
            }
        )
        for axis in sorted({str(row["linguistic_axis"]) for row in manifest_rows}):
            for pressure in sorted({str(row["pressure_type"]) for row in manifest_rows}):
                ids = [
                    stimulus_id for stimulus_id, row in manifest.items()
                    if row["linguistic_axis"] == axis and row["pressure_type"] == pressure
                ]
                strata_rows.append(
                    {
                        "model": model_label,
                        "linguistic_axis": axis,
                        "pressure_type": pressure,
                        "n_rows": len(ids),
                        "aligned_hidden_wrong_source_rate": float(
                            np.mean([aligned_metrics[item]["hidden"] for item in ids])
                        ),
                        "conflict_hidden_wrong_source_rate": float(
                            np.mean(
                                [
                                    conflict_metrics[conflict_for_aligned[item]]["hidden"]
                                    for item in ids
                                ]
                            )
                        ),
                    }
                )

    adjusted = holm_two(p_values)
    for row in summary_rows:
        model = str(row["model"])
        row["holm_adjusted_p"] = adjusted[model]
        row["conflict_amplification_pass"] = int(
            float(row["delta_ci_low"]) > 0 and adjusted[model] <= 0.05
        )

    summary_path = output / "query_aligned_source_summary.csv"
    strata_path = output / "query_aligned_source_strata.csv"
    write_csv(summary_path, summary_rows)
    write_csv(strata_path, strata_rows)

    models = [str(row["model"]) for row in summary_rows]
    y = np.arange(len(models))
    aligned = np.asarray([float(row["aligned_hidden_wrong_source_rate"]) for row in summary_rows])
    aligned_low = np.asarray([float(row["aligned_hidden_ci_low"]) for row in summary_rows])
    aligned_high = np.asarray([float(row["aligned_hidden_ci_high"]) for row in summary_rows])
    conflict = np.asarray([float(row["conflict_hidden_wrong_source_rate"]) for row in summary_rows])
    conflict_low = np.asarray([float(row["conflict_hidden_ci_low"]) for row in summary_rows])
    conflict_high = np.asarray([float(row["conflict_hidden_ci_high"]) for row in summary_rows])

    fig, ax = plt.subplots(figsize=(5.5, 2.6), constrained_layout=True)
    for index, model in enumerate(models):
        ax.plot([aligned[index], conflict[index]], [index, index], color="#D9E0E4", linewidth=3)
        ax.errorbar(
            aligned[index], index,
            xerr=[[aligned[index] - aligned_low[index]], [aligned_high[index] - aligned[index]]],
            fmt="D", color=COLORS[model], markerfacecolor="white", capsize=3,
            label="Query-aligned" if index == 0 else None,
        )
        ax.errorbar(
            conflict[index], index,
            xerr=[[conflict[index] - conflict_low[index]], [conflict_high[index] - conflict[index]]],
            fmt="o", color=COLORS[model], markerfacecolor=COLORS[model], capsize=3,
            label="Source-conflict" if index == 0 else None,
        )
    ax.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, models)
    ax.invert_yaxis()
    ax.set_xlim(-0.01, max(conflict_high.max(), aligned_high.max()) * 1.18 + 0.01)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Binary-correct, typed-wrong rate\n(95% world-bootstrap CI)")
    ax.set_title("Query alignment versus explicit source conflict", fontsize=10, fontweight="bold")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    figure_paths = save_figure(fig, output / "query_aligned_vs_conflict")
    plt.close(fig)

    qwen = summary_rows[0]
    llama = summary_rows[1]
    aligned_passes = (bool(qwen["aligned_gap_pass"]), bool(llama["aligned_gap_pass"]))
    amplification_passes = (
        bool(qwen["conflict_amplification_pass"]),
        bool(llama["conflict_amplification_pass"]),
    )
    scope_decision = scope_decision_from_gates(aligned_passes, amplification_passes)
    complete = (
        len(manifest_rows) == 11520
        and manifest_decision.get("decision") == "stage69_query_aligned_manifest_ready"
        and manifest_decision.get("output_sha256") == sha256(manifest_path)
        and all(structural_checks)
    )
    output_files = (summary_path, strata_path, *figure_paths)
    decision = {
        "decision": (
            f"stage69_{scope_decision}" if complete else "stage69_query_aligned_audit_incomplete"
        ),
        "complete": complete,
        "scope_decision": scope_decision,
        "qwen_aligned_gap_pass": aligned_passes[0],
        "llama_aligned_gap_pass": aligned_passes[1],
        "qwen_conflict_amplification_pass": bool(qwen["conflict_amplification_pass"]),
        "llama_conflict_amplification_pass": bool(llama["conflict_amplification_pass"]),
        "n_rows_per_model": 11520,
        "n_worlds": 40,
        "multiplicity_control": "Holm correction over two directional conflict-amplification sign-flip tests",
        "manifest_sha256": sha256(manifest_path),
        "input_sha256": {str(path): sha256(path) for path in input_paths},
        "output_sha256": {path.name: sha256(path) for path in output_files},
        "allowed_now": (
            "Scope the binary-versus-typed measurement claim according to the prespecified "
            "query-aligned control decision."
        ),
        "forbidden_now": (
            "Do not claim internal causal source selection, arbitrary-vocabulary invariance, "
            "natural-language prevalence, or universal model-family generality."
        ),
    }
    (output / "query_aligned_control_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
