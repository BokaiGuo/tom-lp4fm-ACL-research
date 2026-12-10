#!/usr/bin/env python3
"""Compare exact balanced-label evidence across Qwen2.5 and Llama-3.2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams["svg.hashsalt"] = "tom-stage67-balanced-comparison"

AXES = (
    "description_order",
    "coreference_pronoun_ambiguity",
    "negation_evidential_wording",
)
AXIS_LABELS = {
    "description_order": "Description order",
    "coreference_pronoun_ambiguity": "Reference form",
    "negation_evidential_wording": "Negation/evidence",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(
        stem.with_suffix(".pdf"), bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(
        stem.with_suffix(".png"), dpi=400, bbox_inches="tight",
        metadata={"Software": "ToM Stage 67 balanced-label comparison"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-audit", required=True)
    parser.add_argument("--llama-audit", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    audits = (
        ("Qwen2.5-7B-Instruct", Path(args.qwen_audit)),
        ("Llama-3.2-3B-Instruct", Path(args.llama_audit)),
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    source_rows: list[dict[str, object]] = []
    topology_rows: list[dict[str, object]] = []
    decisions: dict[str, dict[str, object]] = {}
    input_hashes: dict[str, str] = {}
    for model, audit in audits:
        decision_path = audit / "balanced_answer_label_decision.json"
        source_path = audit / "balanced_source_gap.csv"
        topology_path = audit / "balanced_topology_matrix.csv"
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        source = read_csv(source_path)
        topology = read_csv(topology_path)
        if len(source) != 1 or len(topology) != 3:
            raise ValueError(f"{audit}: invalid balanced audit dimensions")
        if set(row["linguistic_axis"] for row in topology) != set(AXES):
            raise ValueError(f"{audit}: missing topology axis")
        decisions[model] = decision
        for path in (decision_path, source_path, topology_path):
            input_hashes[str(path)] = sha256(path)
        row = source[0]
        source_rows.append(
            {
                "model": model,
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "n_label_rotations": int(row["n_label_rotations"]),
                "hidden_wrong_source_rate": float(row["hidden_wrong_source_rate"]),
                "world_bootstrap_ci_low": float(row["world_bootstrap_ci_low"]),
                "world_bootstrap_ci_high": float(row["world_bootstrap_ci_high"]),
                "primary_measurement_gate_pass": int(
                    bool(decision["primary_measurement_gate_pass"])
                ),
            }
        )
        for topology_row in topology:
            topology_rows.append(
                {
                    "model": model,
                    "linguistic_axis": topology_row["linguistic_axis"],
                    "n_worlds": int(topology_row["n_worlds"]),
                    "mean_joint_minus_average_single": float(
                        topology_row["mean_joint_minus_average_single"]
                    ),
                    "bootstrap_ci_low": float(topology_row["bootstrap_ci_low"]),
                    "bootstrap_ci_high": float(topology_row["bootstrap_ci_high"]),
                    "holm_adjusted_p": float(topology_row["holm_adjusted_p"]),
                    "length_direction_stable": int(
                        topology_row["length_direction_stable"]
                    ),
                    "directional_interval_pass": int(
                        topology_row["directional_interval_pass"]
                    ),
                }
            )

    manifest_hashes = {str(decision["manifest_sha256"]) for decision in decisions.values()}
    complete = (
        all(bool(decision.get("complete")) for decision in decisions.values())
        and all(bool(decision.get("role_token_balance_exact")) for decision in decisions.values())
        and all(int(row["n_rows"]) == 11520 for row in source_rows)
        and all(int(row["n_worlds"]) == 40 for row in source_rows)
        and len(manifest_hashes) == 1
    )
    both_primary_pass = complete and all(
        bool(row["primary_measurement_gate_pass"])
        and float(row["world_bootstrap_ci_low"]) > 0
        for row in source_rows
    )

    source_out = output / "cross_family_balanced_source_gap.csv"
    topology_out = output / "cross_family_balanced_topology.csv"
    write_csv(source_out, source_rows)
    write_csv(topology_out, topology_rows)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8))
    colors = {"Qwen2.5-7B-Instruct": "#0072B2", "Llama-3.2-3B-Instruct": "#D55E00"}
    y = np.arange(len(source_rows))
    rates = np.asarray([100 * float(row["hidden_wrong_source_rate"]) for row in source_rows])
    lows = np.asarray([100 * float(row["world_bootstrap_ci_low"]) for row in source_rows])
    highs = np.asarray([100 * float(row["world_bootstrap_ci_high"]) for row in source_rows])
    for index, row in enumerate(source_rows):
        axes[0].errorbar(
            rates[index], index,
            xerr=[[rates[index] - lows[index]], [highs[index] - rates[index]]],
            fmt="D", markersize=6, markerfacecolor="white", markeredgewidth=1.5,
            color=colors[str(row["model"])], capsize=3,
        )
    axes[0].axvline(0, color="#777777", linewidth=0.7)
    axes[0].set_yticks(y, [str(row["model"]) for row in source_rows])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Binary-correct but typed-wrong rows (%)")
    axes[0].set_title("Exact label balance")
    axes[0].grid(axis="x", color="#E5E5E5", linewidth=0.5)

    offsets = {"Qwen2.5-7B-Instruct": -0.12, "Llama-3.2-3B-Instruct": 0.12}
    markers = {"Qwen2.5-7B-Instruct": "o", "Llama-3.2-3B-Instruct": "s"}
    axis_y = {axis: index for index, axis in enumerate(AXES)}
    for model, _ in audits:
        subset = [row for row in topology_rows if row["model"] == model]
        xs = np.asarray([float(row["mean_joint_minus_average_single"]) for row in subset])
        lo = np.asarray([float(row["bootstrap_ci_low"]) for row in subset])
        hi = np.asarray([float(row["bootstrap_ci_high"]) for row in subset])
        ys = np.asarray([axis_y[str(row["linguistic_axis"])] for row in subset]) + offsets[model]
        axes[1].errorbar(
            xs, ys, xerr=np.vstack([xs - lo, hi - xs]), fmt=markers[model],
            color=colors[model], markerfacecolor="white", capsize=2.5,
            linewidth=1.2, label=model,
        )
    axes[1].axvline(0, color="#777777", linewidth=0.7, linestyle="--")
    axes[1].set_yticks(range(len(AXES)), [AXIS_LABELS[axis] for axis in AXES])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Topology effect $\\Gamma$")
    axes[1].set_title("Language-form topology")
    axes[1].grid(axis="x", color="#E5E5E5", linewidth=0.5)
    axes[1].legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout()
    figure_stem = output / "cross_family_balanced_comparison"
    save_figure(fig, figure_stem)
    plt.close(fig)

    output_files = (
        source_out,
        topology_out,
        figure_stem.with_suffix(".pdf"),
        figure_stem.with_suffix(".svg"),
        figure_stem.with_suffix(".png"),
    )
    decision = {
        "decision": (
            "stage67_two_checkpoint_balanced_measurement_replication_validated"
            if both_primary_pass
            else "stage67_two_checkpoint_balanced_measurement_replication_failed"
            if complete
            else "stage67_cross_family_balanced_comparison_incomplete"
        ),
        "complete": complete,
        "both_primary_measurement_gates_pass": both_primary_pass,
        "models": [model for model, _ in audits],
        "n_rows_per_model": 11520,
        "n_worlds": 40,
        "shared_manifest_sha256": next(iter(manifest_hashes)) if len(manifest_hashes) == 1 else None,
        "analysis_role": "named_two_checkpoint_cross_family_replication",
        "input_sha256": input_hashes,
        "output_sha256": {path.name: sha256(path) for path in output_files},
        "allowed_now": (
            "Report exact-balanced-label replication of the behavioral measurement gap "
            "in the named Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct checkpoints."
            if both_primary_pass
            else "Do not claim two-checkpoint balanced-label replication."
        ),
        "forbidden_now": (
            "Do not claim universal model-family transport, arbitrary-vocabulary invariance, "
            "internal causal source selection, or human-like theory of mind."
        ),
    }
    (output / "cross_family_balanced_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
