#!/usr/bin/env python3
"""Build paper-facing artifacts for the bidirectional Stage-57 boundary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


COMPARISONS = ("shuffled", "wrong", "random", "zero")


def point(summary: dict) -> str:
    return f"{summary['mean']:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forward", required=True)
    parser.add_argument("--reverse", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    forward = json.loads(Path(args.forward).read_text(encoding="utf-8"))
    reverse = json.loads(Path(args.reverse).read_text(encoding="utf-8"))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    directions = (
        ("Clause order $\\rightarrow$ coreference", forward),
        ("Coreference $\\rightarrow$ clause order", reverse),
    )
    rows = []
    for label, decision in directions:
        error = decision["pooled_item_clustered_error_reduction"]
        argmax = decision["pooled_item_clustered_argmax_gain"]
        rows.append(
            " & ".join(
                [
                    label,
                    point(error["aligned_vs_shuffled_error_reduction"]),
                    point(error["aligned_vs_wrong_error_reduction"]),
                    point(error["aligned_vs_random_error_reduction"]),
                    point(error["aligned_vs_zero_error_reduction"]),
                    point(argmax["aligned_vs_shuffled_argmax_gain"]),
                ]
            )
            + r" \\"
        )

    table = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{6pt}
\caption{Bidirectional construction-response transport. The four middle
columns report the reduction in response-reconstruction error relative to the
named control; positive values favor same-scenario transport. The final column
is the change in intended-source selection relative to item shuffling.}
\label{tab:construction-transport-boundary}
\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}Xrrrrr}
\toprule
Direction & vs. shuffled & vs. wrong channel & vs. random & vs. zero & Source-selection change \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\end{table*}
"""
    (output / "stage57_construction_transport_table.tex").write_text(
        table, encoding="utf-8"
    )

    report = [
        "# Construction-response reconstruction is not typed controller transport",
        "",
        "Both directions pass the preregistered same-item response-reconstruction gate at all three layers.",
        "Aligned activation deltas beat item-shuffled, wrong-channel, norm-matched random, and zero controls under a 24-item cluster bootstrap.",
        "",
        "Neither direction passes the typed-controller gate. Aligned intervention does not improve intended other-agent argmax success against all controls; its shuffled-control gain is significantly negative in both directions.",
        "",
        "Allowed claim: construction-specific activation state causally reconstructs the paired source response.",
        "",
        "Forbidden claim: response reconstruction identifies or controls the intended typed source.",
    ]
    (output / "stage57_construction_transport_paper_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    decision = {
        "decision": "bidirectional_response_reconstruction_typed_controller_boundary",
        "forward_response_reconstruction": forward["response_reconstruction_gate"],
        "reverse_response_reconstruction": reverse["response_reconstruction_gate"],
        "forward_typed_controller": forward["typed_controller_transport_gate"],
        "reverse_typed_controller": reverse["typed_controller_transport_gate"],
        "allowed_claim": "Bidirectional same-item activation deltas reconstruct construction responses better than all four controls.",
        "forbidden_claim": "The intervention controls the intended typed source or identifies a portable belief controller.",
    }
    (output / "stage57_paper_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
