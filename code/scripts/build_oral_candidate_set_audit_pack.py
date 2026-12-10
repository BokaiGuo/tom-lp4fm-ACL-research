#!/usr/bin/env python3
"""Build research-only displays and bounded utility diagnostics for the fresh bridge."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utility(rows: list[dict[str, str]]) -> dict[str, object]:
    records = []
    for row in rows:
        scores = {
            "queried_belief": float(row["belief_logprob"]),
            "reality": float(row["reality_logprob"]),
            "other_agent": float(row["other_agent_logprob"]),
            "object_distractor": float(row["object_distractor_logprob"]),
        }
        pairwise = scores["queried_belief"] > scores["reality"]
        full = max(scores, key=scores.get) == "queried_belief"
        vulnerability = max(v for k, v in scores.items() if k != "queried_belief") - scores["queried_belief"]
        records.append({"pairwise": pairwise, "hidden": pairwise and not full, "vulnerability": vulnerability})
    eligible = [r for r in records if r["pairwise"]]
    hidden = sum(r["hidden"] for r in eligible)
    prevalence = hidden / len(eligible) if eligible else 0.0
    rows_out = []
    for budget in (0.05, 0.10, 0.20):
        n = max(1, round(len(eligible) * budget))
        selected = sorted(eligible, key=lambda r: r["vulnerability"], reverse=True)[:n]
        found = sum(r["hidden"] for r in selected)
        rows_out.append({
            "review_budget_fraction_of_pairwise_correct": budget,
            "review_n": n,
            "hidden_failures_found": found,
            "hidden_failure_recall": found / hidden if hidden else 0.0,
            "hidden_failure_precision": found / n if n else 0.0,
            "random_review_expected_precision": prevalence,
            "utility_status": "controlled_retrospective_triage_not_prospective_prediction",
        })
    return {
        "decision": "controlled_audit_triage_utility_descriptive",
        "n_rows": len(rows),
        "pairwise_correct": len(eligible),
        "hidden_failures": hidden,
        "hidden_failure_prevalence_among_pairwise_correct": prevalence,
        "budgets": rows_out,
        "claim_boundary": "This is an oracle score-based diagnostic on the controlled bridge; it is not natural-item utility, held-out prediction, or a human-review deployment result.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--landscape", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    landscape_path = Path(args.landscape)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    landscape = json.loads(landscape_path.read_text(encoding="utf-8"))
    models = landscape["models"]
    labels = [m["label"].replace("-Instruct", "") for m in models]
    pair = np.array([m["pairwise_accuracy"] for m in models])
    full = np.array([m["full_set_accuracy"] for m in models])
    gap = np.array([100 * m["pairwise_full_set_gap"] for m in models])
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    width = 0.36
    axes[0].bar(x - width / 2, 100 * pair, width, label="Pairwise", color="#4C78A8")
    axes[0].bar(x + width / 2, 100 * full, width, label="Full candidate set", color="#F58518")
    axes[0].set_xticks(x, labels, rotation=22, ha="right")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Pairwise vs. full-set decision")
    axes[0].legend(frameon=False)
    axes[1].barh(x, gap, color="#54A24B")
    axes[1].set_yticks(x, labels)
    axes[1].set_xlabel("Pairwise − full-set gap (pp)")
    axes[1].set_title("Hidden-failure exposure")
    axes[1].axvline(0, color="black", linewidth=0.8)
    for y, value in zip(x, gap, strict=True):
        axes[1].text(value + 0.25, y, f"{value:.2f}", va="center", fontsize=9)
    fig.suptitle("Fresh bridge: candidate-set vulnerability is model-conditional", y=1.02, fontweight="bold")
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out / f"candidate_set_audit_landscape.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    data_path = out / "candidate_set_audit_landscape_data.csv"
    with data_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "pairwise_accuracy", "full_set_accuracy", "gap_pp", "hidden_failures"])
        writer.writeheader()
        for model in models:
            writer.writerow({
                "model": model["label"],
                "pairwise_accuracy": model["pairwise_accuracy"],
                "full_set_accuracy": model["full_set_accuracy"],
                "gap_pp": 100 * model["pairwise_full_set_gap"],
                "hidden_failures": model["hidden_failures"],
            })
    utility_reports = {}
    for model in models:
        utility_reports[model["label"]] = utility(read_rows(Path(model["path"])))
    utility_path = out / "controlled_triage_utility.json"
    utility_path.write_text(json.dumps({"models": utility_reports, "decision": "controlled_audit_triage_utility_descriptive", "claim_boundary": "No natural-item, held-out, or human-budget utility is established."}, indent=2) + "\n", encoding="utf-8")
    decision = {
        "decision": "oral_candidate_set_audit_pack_complete_research_only",
        "landscape": str(landscape_path),
        "landscape_sha256": sha256(landscape_path),
        "outputs": {name: sha256(out / name) for name in ["candidate_set_audit_landscape.png", "candidate_set_audit_landscape.pdf", "candidate_set_audit_landscape.svg", "candidate_set_audit_landscape_data.csv", "controlled_triage_utility.json"]},
        "natural_human_validation": "blocked_external_observation",
        "benchmark_reversal": landscape["decision_utility"]["benchmark_decision_reversal_observed"],
        "claim_boundary": "Displays and utility diagnostics are controlled-bridge evidence only; they do not substitute for human-validated natural items or held-out prediction.",
    }
    (out / "pack_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
