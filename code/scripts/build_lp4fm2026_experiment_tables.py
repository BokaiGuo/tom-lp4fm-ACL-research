#!/usr/bin/env python3
"""Build reader-facing manuscript tables from the audited result matrices.

The manuscript tables are intentionally narrower than the experiment ledger:
one table answers one scientific question, reports direct point estimates, and
keeps bootstrap limits in the accompanying figures or dedicated appendix
tables. The raw matrices remain the provenance record.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "results" / "oral_readiness_pack_20260707"
OUT = ROOT / "paper" / "lp4fm2026" / "tables"
MANIFEST_OUT = PACK / "lp4fm2026_manuscript_assembly" / "experiment_table_generation_manifest.json"

SOURCE_FILES = [
    PACK / "stage46_independent_linguistic_20260801/cross_pool_gate/stage46_cross_pool_replication_matrix.csv",
    PACK / "stage48_same_item_topology_20260804/audit/stage48_same_item_topology_matrix.csv",
    PACK / "stage49_multitemplate_20260804/full_audit/stage49_template_diversity_matrix.csv",
    PACK / "stage50_evidential_scope_factorial_20260804/audit/stage50_evidential_scope_matrix.csv",
    PACK / "stage51_accessibility_budget_holdout_20260804/audit/stage51_accessibility_budget_prediction_matrix.csv",
    PACK / "stage51_accessibility_budget_holdout_20260804/saturation_model/stage51_saturation_model_comparisons.csv",
    PACK / "stage51_accessibility_budget_holdout_20260804/saturation_model/stage51_saturation_model_decision.json",
    PACK / "stage52_independent_saturation_20260804/audit/stage52_independent_saturation_matrix.csv",
    PACK / "affine_gain_null_audit_20260805/affine_gain_summary.csv",
]

AXIS_LABELS = {
    "description_order": "Description order",
    "coreference_pronoun_ambiguity": "Reference form",
    "negation_evidential_wording": "Negation/evidence",
    "role_label_vs_name": "Role label/name",
}

FORM_LABELS = {
    "passive_global_reportative": "Passive + global reportative",
    "passive_local_reportative": "Passive + local reportative",
    "passive_global_factive": "Passive + global factive",
    "passive_local_factive": "Passive + local factive",
}

CONTRAST_LABELS = {
    "active_unembedded": "Active, unembedded",
    "passive_unembedded": "Passive, unembedded",
    "global_reportative": "Global reportative",
    "local_reportative": "Local reportative",
    "global_factive": "Global factive",
    "local_factive": "Local factive",
    "passive_minus_active_unembedded": "Passive minus active",
    "reportative_locality": "Reportative locality",
    "factive_locality": "Factive locality",
    "reportative_specific_scope": "Reportative-specific locality",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def f3(value: str | float) -> str:
    return f"{float(value):.3f}"


def tex_text(value: object) -> str:
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("#", r"\#")):
        text = text.replace(old, new)
    return text


def tex_row(*values: object) -> str:
    return " & ".join(tex_text(value) for value in values) + r" \\" 


def write(name: str, lines: Iterable[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def experiment_inventory() -> None:
    rows = [
        ("Surface-axis discovery", 80, "Initial wording contrasts"),
        ("Independent pressure pool", 80, "Item-disjoint portability test"),
        ("Typed-conflict comparison", 30, "Single versus joint source conflict"),
        ("Cross-realization comparison", 30, "Alternative linguistic realizations"),
        ("Construction factorial", 30, "Voice, locality, and attribution"),
        ("Held-out compound test", 30, "Frozen additive prediction"),
        ("Independent confirmation", 20, "New synthetic scenarios"),
    ]
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Scenario pools used in the experiments. Scenarios, rather than individual prompt rows, are the independent sampling units.}",
        r"\label{tab:experiment-inventory}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xr>{\raggedright\arraybackslash}X}",
        r"\toprule", r"Analysis & Scenarios & Purpose \\ ", r"\midrule",
    ]
    lines.extend(tex_row(*row) for row in rows)
    lines += [
        r"\bottomrule", r"\end{tabularx}", r"\end{table}",
    ]
    write("experiment_inventory.tex", lines)


def main_evidence_ladder() -> None:
    rows = read_csv(PACK / "stage48_same_item_topology_20260804/audit/stage48_same_item_topology_matrix.csv")
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Typed source-arbitration interactions under joint role--object conflict. Each entry is the mean joint-minus-average-single contrast at the stated context length; larger absolute values indicate a stronger departure from the average single-source effect. Scenarios are the independent sampling units.}",
        r"\label{tab:key-estimates}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xrrr}", r"\toprule",
        r"Linguistic contrast & 1,024 tokens & 2,048 tokens & Pooled interaction \\ ", r"\midrule",
    ]
    for row in rows:
        if row["linguistic_axis"] not in {
            "description_order", "coreference_pronoun_ambiguity", "negation_evidential_wording"
        }:
            continue
        lines.append(tex_row(
            AXIS_LABELS[row["linguistic_axis"]],
            f3(row["interaction_1024"]),
            f3(row["interaction_2048"]),
            f3(row["mean_composite_minus_single"]),
        ))
    lines += [
        r"\bottomrule", r"\end{tabularx}", r"\end{table}",
    ]
    write("main_evidence_ladder.tex", lines)


def same_item_table() -> None:
    rows = read_csv(PACK / "stage48_same_item_topology_20260804/audit/stage48_same_item_topology_matrix.csv")
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Within-scenario typed-conflict interactions at two context lengths. The pooled interaction averages the two lengths. The first three contrasts were specified before analysis; role label versus name is exploratory.}",
        r"\label{tab:same-item}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xrrr}", r"\toprule",
        r"Language form & 1,024 tokens & 2,048 tokens & Pooled interaction \\ ", r"\midrule",
    ]
    for row in rows:
        lines.append(tex_row(
            AXIS_LABELS[row["linguistic_axis"]], f3(row["interaction_1024"]),
            f3(row["interaction_2048"]), f3(row["mean_composite_minus_single"]),
        ))
    lines += [
        r"\bottomrule", r"\end{tabularx}", r"\end{table}",
    ]
    write("appendix_same_item.tex", lines)


def multitemplate_table() -> None:
    rows = read_csv(PACK / "stage49_multitemplate_20260804/full_audit/stage49_template_diversity_matrix.csv")
    labels = {
        "canonical_narrative": "Canonical narrative",
        "structured_event_log": "Structured event log",
        "passive_voice_report": "Passive-voice report",
        "compact_indirect_report": "Compact indirect report",
        "aggregate": "Aggregate",
    }
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Typed interactions across four realization families. Each entry is the mean joint-minus-average-single contrast over 30 scenarios; aggregate rows average the four realizations.}",
        r"\label{tab:multitemplate}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}p{0.25\columnwidth}Xr}", r"\toprule",
        r"Language axis & Realization & Typed interaction \\ ", r"\midrule",
    ]
    for axis in ["description_order", "coreference_pronoun_ambiguity", "negation_evidential_wording"]:
        for row in [item for item in rows if item["linguistic_axis"] == axis]:
            lines.append(tex_row(
                AXIS_LABELS[axis], labels[row["template_family"]],
                f3(row["mean_topology_interaction"]),
            ))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabularx}",
        r"\end{table}",
    ]
    write("appendix_multitemplate.tex", lines)


def factorial_table() -> None:
    rows = read_csv(PACK / "stage50_evidential_scope_factorial_20260804/audit/stage50_evidential_scope_matrix.csv")
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Construction-factorial contrasts over the same 30 world instances. The first block reports form effects; the second reports named contrasts against the active unembedded baseline.}",
        r"\label{tab:factorial}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}p{0.25\columnwidth}Xr}", r"\toprule",
        r"Contrast family & Construction or contrast & Typed contrast \\ ", r"\midrule",
    ]
    for row in rows:
        family = "Form effect" if row["estimand"].startswith("topology") else "Factorial contrast"
        lines.append(tex_row(
            family, CONTRAST_LABELS[row["contrast"]], f3(row["mean"]),
        ))
    lines += [
        r"\bottomrule", r"\end{tabularx}", r"\end{table}",
    ]
    write("appendix_factorial.tex", lines)


def holdout_table() -> None:
    rows = read_csv(PACK / "stage51_accessibility_budget_holdout_20260804/audit/stage51_accessibility_budget_prediction_matrix.csv")
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Responses on unseen passive-by-embedding compounds. Voice and locality costs are estimated from the non-compound cells and fixed before scoring. The compound residual is the observed response minus the additive prediction.}",
        r"\label{tab:holdout}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xrrr}", r"\toprule",
        r"Compound & Observed response & Additive prediction & Compound residual \\ ", r"\midrule",
    ]
    for row in rows:
        lines.append(tex_row(
            FORM_LABELS[row["held_out_form"]], f3(row["actual_mean"]),
            f3(row["predicted_mean"]), f3(row["mean_residual"]),
        ))
    lines += [
        r"\bottomrule", r"\end{tabularx}", r"\end{table}",
    ]
    write("appendix_holdout.tex", lines)


def model_comparison_table() -> None:
    decision = read_json(PACK / "stage51_accessibility_budget_holdout_20260804/saturation_model/stage51_saturation_model_decision.json")
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
        r"\caption{Predictive error on the first held-out compound set. Lower mean absolute error indicates closer prediction of the observed compound response. The weakest-link and average-saturation predictors both improve on additivity, but their direct comparison does not identify a unique composition operator.}",
        r"\label{tab:model-comparison}",
        r"\begin{tabular}{lr}", r"\toprule", r"Predictor & Mean absolute error \\ ", r"\midrule",
    ]
    for name, value in decision["pooled_mae"].items():
        lines.append(tex_row(name.replace("_", " ").title(), f3(value)))
    lines += [
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    write("appendix_model_comparison.tex", lines)


def independent_table() -> None:
    rows = read_csv(PACK / "stage52_independent_saturation_20260804/audit/stage52_independent_saturation_matrix.csv")
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Compound residuals on 20 new scenarios per predicate. The residual is the observed response minus the frozen additive prediction.}",
        r"\label{tab:independent-saturation}",
        r"\begin{tabular}{lr}", r"\toprule", r"Predicate & Compound residual \\ ", r"\midrule",
    ]
    for row in rows:
        lines.append(tex_row(
            row["predicate"].title(), f3(row["mean_saturation_residual"]),
        ))
    lines += [
        r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\vspace{4pt}",
        r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Paired reductions in absolute prediction error on the independent scenarios. Positive values indicate lower error than additivity.}",
        r"\label{tab:independent-predictor-gains}",
        r"\begin{tabular}{lrr}", r"\toprule", r"Predicate & Weakest-link reduction & Average-saturation reduction \\ ", r"\midrule",
    ]
    for row in rows:
        lines.append(tex_row(
            row["predicate"].title(), f3(row["weakest_mae_gain"]), f3(row["average_mae_gain"]),
        ))
    lines += [
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    write("appendix_independent.tex", lines)


def affine_gain_table() -> None:
    rows = read_csv(PACK / "affine_gain_null_audit_20260805/affine_gain_summary.csv")
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Affine transfer from Qwen2.5-7B-Instruct to Qwen3-8B, fitted on individual constructions. The error change compares the aligned compound prediction with the training-fold target mean; positive values favor the aligned prediction.}",
        r"\label{tab:affine-gain}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xrrrr}", r"\toprule",
        r"Predicate & Slope & Compound error & Residual error & Error change relative to mean \\ ", r"\midrule",
    ]
    for row in rows:
        lines.append(tex_row(
            row["predicate"].title(), f3(row["mean_slope"]),
            f3(row["compound_aligned_mae"]), f3(row["residual_aligned_mae"]),
            f3(row["compound_vs_intercept_gain"]),
        ))
    lines += [
        r"\bottomrule", r"\end{tabularx}", r"\end{table}",
    ]
    write("appendix_affine_gain.tex", lines)


def linguistic_arms_table() -> None:
    rows = [
        ("Description order", "role-first", "Identify the comparison character before excluding competing states."),
        ("Description order", "state-first", "Exclude reality and the queried belief before naming the comparison state."),
        ("Reference", "name-explicit", "Name both queried and comparison characters explicitly."),
        ("Reference", "pronoun-resolved", "Introduce the comparison character, then use a resolved pronoun."),
        ("Reference", "pronoun-ambiguous", "Present two characters and use an underspecified pronoun."),
        ("Negation/evidence", "affirmative-direct", "Affirmatively request the comparison character's belief."),
        ("Negation/evidence", "negated-exclusion", "Exclude queried belief and reality before requesting the target."),
        ("Negation/evidence", "source-explicit", "Frame the answer as following the comparison character's evidence."),
        ("Role label/name", "role-label", "Refer to comparison and queried agents only by role."),
        ("Role label/name", "name-explicit", "Replace role labels with character names."),
    ]
    lines = [
        r"\begin{table}[H]", r"\centering", r"\footnotesize",
        r"\caption{Linguistic intervention inventory. Full prompt strings are generated deterministically from underlying structured world states and released in the stimulus manifests.}",
        r"\label{tab:linguistic-arms}",
        r"\begin{tabularx}{\columnwidth}{ll>{\raggedright\arraybackslash}X}", r"\toprule",
        r"Axis & Arm & Controlled linguistic operation \\ ", r"\midrule",
    ]
    lines.extend(tex_row(*row) for row in rows)
    lines += [
        r"\bottomrule", r"\end{tabularx}", r"\end{table}",
    ]
    write("appendix_linguistic_arms.tex", lines)


def main() -> None:
    experiment_inventory()
    main_evidence_ladder()
    same_item_table()
    multitemplate_table()
    factorial_table()
    holdout_table()
    model_comparison_table()
    independent_table()
    affine_gain_table()
    linguistic_arms_table()
    outputs = sorted(OUT.glob("*.tex"))
    manifest = {
        "decision": "lp4fm2026_reader_facing_tables_generated_from_audited_sources",
        "source_files": [{"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for path in SOURCE_FILES],
        "output_tables": [{"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for path in outputs],
        "n_output_tables": len(outputs),
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(outputs)} LaTeX tables to {OUT}")


if __name__ == "__main__":
    main()
