#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


RUNS = {
    "Qwen2.5-7B-Instruct-fp16": Path(
        "runs/qwen25_7b_description_sufficiency_ledger"
    ),
    "Qwen2.5-1.5B-Instruct-fp16": Path(
        "runs/qwen25_15b_description_sufficiency_ledger"
    ),
}

INFO_ORDER = ["L0", "L1", "L2", "L3"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def load_run(label: str, base: Path) -> dict[str, Any]:
    scores = read_csv(base / "scores_40items_float16.csv")
    summary = read_csv(base / "summary_40items_float16.csv")
    stimuli = [json.loads(line) for line in (base / "stimuli_40items.jsonl").open()]
    return {
        "label": label,
        "base": base,
        "scores": scores,
        "summary": summary,
        "stimuli": stimuli,
    }


def sufficiency_rows(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for label, run in runs.items():
        by_cell = {
            (row["pressure_type"], row["context_target_tokens"], row["info_level"]): row
            for row in run["summary"]
        }
        for pressure in sorted({row["pressure_type"] for row in run["summary"]}):
            for length in sorted({row["context_target_tokens"] for row in run["summary"]}, key=int):
                l0 = by_cell[(pressure, length, "L0")]
                l1 = by_cell[(pressure, length, "L1")]
                l3 = by_cell[(pressure, length, "L3")]
                out.append(
                    {
                        "model": label,
                        "pressure_type": pressure,
                        "context_target_tokens": length,
                        "l0_accuracy": f(l0, "accuracy"),
                        "l1_accuracy": f(l1, "accuracy"),
                        "l3_accuracy": f(l3, "accuracy"),
                        "l1_minus_l0_accuracy": f(l1, "accuracy") - f(l0, "accuracy"),
                        "l3_minus_l1_accuracy": f(l3, "accuracy") - f(l1, "accuracy"),
                        "l0_binding_margin": f(l0, "mean_binding_margin"),
                        "l1_binding_margin": f(l1, "mean_binding_margin"),
                        "l3_binding_margin": f(l3, "mean_binding_margin"),
                        "l1_minus_l0_binding_margin": f(l1, "mean_binding_margin")
                        - f(l0, "mean_binding_margin"),
                        "l3_minus_l1_binding_margin": f(l3, "mean_binding_margin")
                        - f(l1, "mean_binding_margin"),
                    }
                )
    return out


def typed_distribution_rows(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for label, run in runs.items():
        grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
        for row in run["scores"]:
            grouped[
                (row["pressure_type"], row["context_target_tokens"], row["info_level"])
            ].append(row)
        for (pressure, length, info), rows in sorted(grouped.items()):
            argmax = Counter(row["typed_argmax"] for row in rows)
            ledger = Counter(row["ledger_expected_failure_type"] or "none" for row in rows)
            total = len(rows)
            out.append(
                {
                    "model": label,
                    "pressure_type": pressure,
                    "context_target_tokens": length,
                    "info_level": info,
                    "n": total,
                    "queried_belief_rate": argmax["queried_belief"] / total,
                    "reality_rate": argmax["reality"] / total,
                    "other_agent_rate": argmax["other_agent"] / total,
                    "object_distractor_rate": argmax["object_distractor"] / total,
                    "ledger_other_agent_rate": ledger["other_agent"] / total,
                    "ledger_object_distractor_rate": ledger["object_distractor"] / total,
                }
            )
    return out


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def make_figures(runs: dict[str, dict[str, Any]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    colors = {"L0": "#4C78A8", "L1": "#F58518", "L2": "#54A24B", "L3": "#B279A2"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for ax, (label, run) in zip(axes.flat, runs.items()):
        summary = run["summary"]
        for pressure in ["object_decoy", "role_object_decoy"]:
            sub = [row for row in summary if row["pressure_type"] == pressure]
            xbase = 0 if pressure == "object_decoy" else 3
            for offset, length in enumerate(["1024", "2048"]):
                rows = {
                    row["info_level"]: row
                    for row in sub
                    if row["context_target_tokens"] == length
                }
                xs = [xbase + offset + i * 0.12 for i in range(len(INFO_ORDER))]
                ys = [f(rows[level], "accuracy") for level in INFO_ORDER]
                ax.bar(
                    xs,
                    ys,
                    width=0.11,
                    color=[colors[level] for level in INFO_ORDER],
                    label="info" if (xbase == 0 and offset == 0) else None,
                )
        ax.set_title(label)
        ax.set_xticks([0.18, 1.18, 3.18, 4.18])
        ax.set_xticklabels(["obj-1024", "obj-2048", "comb-1024", "comb-2048"], rotation=20)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("binding accuracy")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[level]) for level in INFO_ORDER
    ]
    fig.legend(handles, INFO_ORDER, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "figure_accuracy_sufficiency.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (label, run) in zip(axes, runs.items()):
        summary = run["summary"]
        for pressure, marker in [("object_decoy", "o"), ("role_object_decoy", "s")]:
            for length, linestyle in [("1024", "-"), ("2048", "--")]:
                rows = {
                    row["info_level"]: row
                    for row in summary
                    if row["pressure_type"] == pressure
                    and row["context_target_tokens"] == length
                }
                ax.plot(
                    INFO_ORDER,
                    [f(rows[level], "mean_binding_margin") for level in INFO_ORDER],
                    marker=marker,
                    linestyle=linestyle,
                    label=f"{pressure}-{length}",
                )
        ax.axhline(0, color="#444444", linewidth=0.8)
        ax.set_title(label)
        ax.set_ylabel("mean binding margin")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figure_binding_margin_curve.png", dpi=180)
    plt.close(fig)


def write_report(
    runs: dict[str, dict[str, Any]],
    suff_rows: list[dict[str, Any]],
    typed_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    report = out_dir / "description_sufficiency_ledger_report.md"
    seven = [row for row in suff_rows if row["model"].startswith("Qwen2.5-7B")]
    one5 = [row for row in suff_rows if row["model"].startswith("Qwen2.5-1.5B")]
    rows = []
    for label, run in runs.items():
        rows.append(
            {
                "model": label,
                "stimuli": len(run["stimuli"]),
                "scores": len(run["scores"]),
                "summary": len(run["summary"]),
                "exact_lengths": sum(bool(row["context_length_hit"]) for row in run["stimuli"]),
            }
        )

    lines = [
        "# Description-Sufficiency Ledger Screen",
        "",
        "Date: 2026-07-08",
        "",
        "## Status",
        "",
        "Both queued non-low-bit runs completed in float16. This is Stage-2 behavior evidence for the ledger-enabled hard pressure family. It is not yet mechanistic evidence.",
        "",
        "## Run Audit",
        "",
        markdown_table(rows, ["model", "stimuli", "scores", "summary", "exact_lengths"]),
        "",
        "## Main Finding",
        "",
        "The 7B run shows a strong description-sufficiency effect, but it is not monotonic. L1 is often worse than L0, while L3 recovers accuracy and binding margin. This is exactly the kind of threshold pattern suggested by the task-description/ICL literature.",
        "",
        "For 7B object-decoy rows, L1 collapses to near floor while L3 recovers:",
        "",
        markdown_table(
            [row for row in seven if row["pressure_type"] == "object_decoy"],
            [
                "context_target_tokens",
                "l0_accuracy",
                "l1_accuracy",
                "l3_accuracy",
                "l1_minus_l0_accuracy",
                "l3_minus_l1_accuracy",
                "l1_minus_l0_binding_margin",
                "l3_minus_l1_binding_margin",
            ],
        ),
        "",
        "The 1.5B model is less instruction-stable and exposes stronger ledger-expected role/object substitutions under combined pressure:",
        "",
        markdown_table(
            [row for row in one5 if row["pressure_type"] == "role_object_decoy"],
            [
                "context_target_tokens",
                "l0_accuracy",
                "l1_accuracy",
                "l3_accuracy",
                "l1_minus_l0_accuracy",
                "l3_minus_l1_accuracy",
                "l1_minus_l0_binding_margin",
                "l3_minus_l1_binding_margin",
            ],
        ),
        "",
        "## Typed Failure Boundary",
        "",
        "- 7B object-decoy errors are mostly reality substitutions, not object substitutions. This supports a description-sufficiency claim, but not yet an object-binding substitution claim for 7B.",
        "- 7B combined pressure has some wrong-agent substitutions, but still mostly preserves queried belief under L0/L2/L3.",
        "- 1.5B combined pressure produces many ledger-expected wrong-agent/object failures. This is useful as a weak-model contrast and for debugging the ledger, not as the main model claim.",
        "",
        "## Figures",
        "",
        "- `figure_accuracy_sufficiency.png`",
        "- `figure_binding_margin_curve.png`",
        "",
        "## Claim Boundary",
        "",
        "Allowed now:",
        "",
        "- The repo has a ledger-enabled hard-pressure pipeline with real non-low-bit Qwen results.",
        "- Qwen2.5-7B-Instruct shows a nonmonotonic description-sufficiency curve under object pressure: insufficient L1 descriptions can be worse than L0, while L3 recovers binding performance.",
        "- Qwen2.5-1.5B-Instruct exposes typed ledger failures under combined role/object pressure.",
        "",
        "Forbidden still:",
        "",
        "- Do not claim L3 generally protects internal belief representations.",
        "- Do not claim the transformation ledger has discovered disentangled mental-state factors.",
        "- Do not claim object-substitution is the dominant 7B failure; in this run, reality substitution dominates 7B object-decoy failures.",
        "- Do not promote this to mechanism evidence before role-coded probes and same-length patching.",
        "",
        "## Next Gate",
        "",
        "The next decisive experiment is not another easy accuracy run. Run policy-pressure crossing on the same ledger rows:",
        "",
        "```text",
        "pressure_type in {object_decoy, role_object_decoy}",
        "info_level in {L0, L1, L2, L3, L3-mis-reality, L3-mis-other-agent, L3-mis-object}",
        "context_target_tokens in {1024, 2048}",
        "model = Qwen2.5-7B-Instruct float16",
        "```",
        "",
        "Success requires policy-compliance changes that are typed by the ledger, not a uniform collapse to reality.",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="results/description_sufficiency_ledger_20260708",
    )
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = {label: load_run(label, base) for label, base in RUNS.items()}
    suff_rows = sufficiency_rows(runs)
    typed_rows = typed_distribution_rows(runs)
    write_csv(out_dir / "description_sufficiency_deltas.csv", suff_rows)
    write_csv(out_dir / "typed_failure_distribution.csv", typed_rows)
    make_figures(runs, out_dir)
    write_report(runs, suff_rows, typed_rows, out_dir)
    print(f"wrote report to {out_dir / 'description_sufficiency_ledger_report.md'}")
    print(f"wrote {len(suff_rows)} sufficiency rows")
    print(f"wrote {len(typed_rows)} typed-distribution rows")


if __name__ == "__main__":
    main()
