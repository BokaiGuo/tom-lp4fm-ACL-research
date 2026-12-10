#!/usr/bin/env python3
"""Build an internal number-to-artifact registry without touching manuscript files."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/coling2027/numeric_trace_registry_20261001"
DOC = ROOT / "docs/research/coling2027_numeric_trace_registry_20261001.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_row(path: Path, field: str, value: str) -> dict[str, str]:
    matches = [row for row in read_csv(path) if row[field] == value]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one row where {field}={value!r}")
    return matches[0]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    sources = {
        "stage58": ROOT / "results/coling2027/stage58_independent_topology_20260930/audit/stage58_independent_topology_matrix.csv",
        "balanced": ROOT / "results/coling2027/stage68_balanced_source_identifiability_20261001/balanced_accuracy_source_summary.csv",
        "aligned": ROOT / "results/coling2027/stage69_query_aligned_control_20261001/audit_qwen_frozen_manifest/query_aligned_source_summary.csv",
        "qwen_multitoken": ROOT / "results/coling2027/accuracy_source_identifiability_20260930/accuracy_source_summary.csv",
        "qwen_topology": ROOT / "results/coling2027/multitoken_robustness_20260930/audit/multitoken_topology_matrix.csv",
        "llama_multitoken": ROOT / "results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_source_summary.csv",
        "llama_topology": ROOT / "results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_topology_diagnostic.csv",
        "deepseek_multitoken": ROOT / "results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_source_summary.csv",
        "deepseek_topology": ROOT / "results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_topology_diagnostic.csv",
        "qwen3b_multitoken": ROOT / "results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_source_summary.csv",
        "qwen3b_topology": ROOT / "results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_topology_diagnostic.csv",
        "mistral_multitoken": ROOT / "results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_source_summary.csv",
        "mistral_topology": ROOT / "results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_topology_diagnostic.csv",
        "mistral_lexical_b_multitoken": ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_source_summary.csv",
        "mistral_lexical_b_topology": ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_topology_diagnostic.csv",
        "mistral_lexical_profile_comparison": ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_lexical_profile_comparison.csv",
        "wrong_source_margin": ROOT / "results/coling2027/stage75_wrong_source_margin_20261001/primary_margin_status.csv",
        "matched_single": ROOT / "results/coling2027/stage60_qwen25_base_independent_topology_20260930/audit/stage60_paired_checkpoint_contrast.csv",
        "matched_multitoken": ROOT / "results/coling2027/stage61_qwen25_base_multitoken_20260930/audit/stage61_multitoken_paired_checkpoint_contrast.csv",
        "strict": ROOT / "results/coling2027/strict_stimulus_audit_20260930/strict_stimulus_decision.json",
        "sensitivity": ROOT / "results/coling2027/small_n_outlier_sensitivity_20260930/small_n_sensitivity_decision.json",
    }
    decisions = (
        ROOT / "results/coling2027/stage58_independent_topology_20260930/audit/stage58_independent_topology_decision.json",
        ROOT / "results/coling2027/stage68_balanced_source_identifiability_20261001/balanced_source_identifiability_decision.json",
        ROOT / "results/coling2027/stage69_query_aligned_control_20261001/audit_qwen_frozen_manifest/query_aligned_control_decision.json",
        ROOT / "results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_decision.json",
        ROOT / "results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_decision.json",
        ROOT / "results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_decision.json",
        ROOT / "results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_decision.json",
        ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_decision.json",
        ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_lexical_profile_decision.json",
        ROOT / "results/coling2027/stage75_wrong_source_margin_20261001/stage75_decision.json",
    )
    for path in (*sources.values(), *decisions):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not all(json.loads(path.read_text(encoding="utf-8")).get("complete") for path in decisions):
        raise SystemExit("one or more upstream decisions are incomplete")

    stage58 = {
        axis: csv_row(sources["stage58"], "linguistic_axis", axis)
        for axis in (
            "description_order",
            "coreference_pronoun_ambiguity",
            "negation_evidential_wording",
        )
    }
    balanced = {
        model: csv_row(sources["balanced"], "model", model)
        for model in ("Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct")
    }
    aligned = {
        model: csv_row(sources["aligned"], "model", model)
        for model in ("Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct")
    }
    qwen_multi = csv_row(
        sources["qwen_multitoken"], "dataset", "multitoken_independent_instruct"
    )
    qwen_topology = {
        axis: csv_row(sources["qwen_topology"], "linguistic_axis", axis)
        for axis in (
            "description_order",
            "coreference_pronoun_ambiguity",
            "negation_evidential_wording",
        )
    }
    llama_multi = read_csv(sources["llama_multitoken"])[0]
    llama_topology = {
        axis: csv_row(sources["llama_topology"], "linguistic_axis", axis)
        for axis in (
            "description_order",
            "coreference_pronoun_ambiguity",
            "negation_evidential_wording",
        )
    }
    deepseek_multi = read_csv(sources["deepseek_multitoken"])[0]
    deepseek_topology = {
        axis: csv_row(sources["deepseek_topology"], "linguistic_axis", axis)
        for axis in (
            "description_order",
            "coreference_pronoun_ambiguity",
            "negation_evidential_wording",
        )
    }
    qwen3b_multi = read_csv(sources["qwen3b_multitoken"])[0]
    qwen3b_topology = {
        axis: csv_row(sources["qwen3b_topology"], "linguistic_axis", axis)
        for axis in (
            "description_order",
            "coreference_pronoun_ambiguity",
            "negation_evidential_wording",
        )
    }
    mistral_multi = read_csv(sources["mistral_multitoken"])[0]
    mistral_topology = {
        axis: csv_row(sources["mistral_topology"], "linguistic_axis", axis)
        for axis in (
            "description_order",
            "coreference_pronoun_ambiguity",
            "negation_evidential_wording",
        )
    }
    mistral_lexical_b_multi = read_csv(sources["mistral_lexical_b_multitoken"])[0]
    mistral_lexical_b_topology = {
        axis: csv_row(sources["mistral_lexical_b_topology"], "linguistic_axis", axis)
        for axis in (
            "description_order",
            "coreference_pronoun_ambiguity",
            "negation_evidential_wording",
        )
    }
    mistral_lexical_comparison = read_csv(sources["mistral_lexical_profile_comparison"])[0]
    wrong_source_margin = read_csv(sources["wrong_source_margin"])
    matched_single = {row["linguistic_axis"]: row for row in read_csv(sources["matched_single"])}
    matched_multitoken = {row["linguistic_axis"]: row for row in read_csv(sources["matched_multitoken"])}
    strict = json.loads(sources["strict"].read_text(encoding="utf-8"))
    sensitivity = json.loads(sources["sensitivity"].read_text(encoding="utf-8"))

    rows: list[dict[str, str]] = []

    def add(
        trace_id: str,
        claim_slot: str,
        source_key: str,
        selector: str,
        values: dict[str, Any],
        producer: str,
        interpretation: str,
        boundary: str,
    ) -> None:
        source = sources[source_key]
        rows.append(
            {
                "trace_id": trace_id,
                "claim_slot": claim_slot,
                "values_json": json.dumps(values, sort_keys=True),
                "source_path": str(source.relative_to(ROOT)),
                "source_selector": selector,
                "producer_script": producer,
                "source_sha256": sha256(source),
                "allowed_interpretation": interpretation,
                "forbidden_extension": boundary,
            }
        )

    for index, axis in enumerate(stage58, start=1):
        row = stage58[axis]
        add(
            f"T{index:02d}",
            f"independent_qwen_topology_{axis}",
            "stage58",
            f"linguistic_axis={axis}",
            {
                "n_worlds": int(row["n_independent_worlds"]),
                "mean_gamma": float(row["mean_joint_minus_average_single"]),
                "ci_low": float(row["bootstrap_ci_low"]),
                "ci_high": float(row["bootstrap_ci_high"]),
                "holm_adjusted_p": float(row["holm_adjusted_p"]),
                "replication_pass": int(row["replication_pass"]),
            },
            "scripts/build_stage58_independent_topology_audit.py",
            "Qwen2.5-7B-Instruct independent-world typed-topology result for this named axis.",
            "No human psycholinguistic or model-family generality claim.",
        )

    for offset, model in enumerate(balanced, start=4):
        row = balanced[model]
        add(
            f"T{offset:02d}",
            f"exact_label_balance_{model}",
            "balanced",
            f"model={model}",
            {
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "n_label_rotations": int(row["n_label_rotations"]),
                "binary_rate": float(row["binary_correct_rate"]),
                "typed_rate": float(row["typed_correct_rate"]),
                "hidden_rate": float(row["hidden_wrong_source_rate"]),
                "hidden_ci_low": float(row["hidden_world_bootstrap_ci_low"]),
                "hidden_ci_high": float(row["hidden_world_bootstrap_ci_high"]),
            },
            "scripts/build_stage68_balanced_source_identifiability.py",
            "Binary accuracy conceals typed wrong-source capture after exact cyclic label balance.",
            "No arbitrary-vocabulary or universal family invariance claim.",
        )

    for offset, model in enumerate(aligned, start=6):
        row = aligned[model]
        add(
            f"T{offset:02d}",
            f"query_aligned_control_{model}",
            "aligned",
            f"model={model}",
            {
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "aligned_hidden_rate": float(row["aligned_hidden_wrong_source_rate"]),
                "aligned_hidden_ci_low": float(row["aligned_hidden_ci_low"]),
                "aligned_hidden_ci_high": float(row["aligned_hidden_ci_high"]),
                "conflict_minus_aligned": float(row["conflict_minus_aligned_hidden_rate"]),
                "delta_ci_low": float(row["delta_ci_low"]),
                "delta_ci_high": float(row["delta_ci_high"]),
                "holm_adjusted_p": float(row["holm_adjusted_p"]),
            },
            "scripts/build_stage69_query_aligned_control_audit.py",
            "The measurement gap persists when instruction and query both target queried belief.",
            "Conflict amplification is checkpoint-specific and not an internal mechanism claim.",
        )

    add(
        "T08",
        "qwen_complete_two_token_measurement_gap",
        "qwen_multitoken",
        "dataset=multitoken_independent_instruct",
        {
            "n_rows": int(qwen_multi["n_rows"]),
            "n_worlds": int(qwen_multi["n_worlds"]),
            "binary_rate": float(qwen_multi["binary_correct_rate"]),
            "typed_rate": float(qwen_multi["typed_correct_rate"]),
            "hidden_rate": float(qwen_multi["hidden_wrong_source_rate"]),
            "hidden_ci_low": float(qwen_multi["cluster_bootstrap_ci_low"]),
            "hidden_ci_high": float(qwen_multi["cluster_bootstrap_ci_high"]),
        },
        "scripts/build_coling_accuracy_source_identifiability.py",
        "The measurement gap survives summed two-token sequence scoring in Qwen2.5-7B-Instruct.",
        "Fixed phrases do not establish arbitrary-vocabulary invariance.",
    )
    add(
        "T09",
        "llama_complete_two_token_measurement_gap",
        "llama_multitoken",
        "single summary row",
        {
            "n_rows": int(llama_multi["n_rows"]),
            "n_worlds": int(llama_multi["n_worlds"]),
            "binary_rate": float(llama_multi["full_sequence_binary_correct_rate"]),
            "typed_rate": float(llama_multi["full_sequence_typed_correct_rate"]),
            "hidden_rate": float(llama_multi["full_sequence_hidden_wrong_source_rate"]),
            "hidden_ci_low": float(llama_multi["full_sequence_hidden_ci_low"]),
            "hidden_ci_high": float(llama_multi["full_sequence_hidden_ci_high"]),
        },
        "scripts/build_stage70_llama_multitoken_audit.py",
        "The measurement gap survives summed two-token sequence scoring in Llama-3.2-3B-Instruct.",
        "No matched Llama Base/Instruct or topology-invariance claim.",
    )
    add(
        "T10",
        "llama_single_to_full_interface_shift",
        "llama_multitoken",
        "single summary row",
        {
            "matched_single_hidden_rate": float(llama_multi["matched_single_hidden_wrong_source_rate"]),
            "full_minus_single_hidden_rate": float(llama_multi["full_minus_single_hidden_rate"]),
            "delta_ci_low": float(llama_multi["delta_ci_low"]),
            "delta_ci_high": float(llama_multi["delta_ci_high"]),
            "two_sided_sign_flip_p": float(llama_multi["two_sided_sign_flip_p"]),
        },
        "scripts/build_stage70_llama_multitoken_audit.py",
        "No directional single-to-full measurement shift is detected on the matched worlds.",
        "A non-significant difference is not evidence of equivalence.",
    )
    add(
        "T11",
        "llama_full_sequence_topology_boundary",
        "llama_topology",
        "all three linguistic_axis rows",
        {
            axis: {
                "gamma": float(row["full_sequence_gamma"]),
                "ci_low": float(row["full_sequence_ci_low"]),
                "ci_high": float(row["full_sequence_ci_high"]),
            }
            for axis, row in llama_topology.items()
        },
        "scripts/build_stage70_llama_multitoken_audit.py",
        "All three Llama full-sequence topology intervals include zero.",
        "Measurement robustness does not imply topology invariance.",
    )
    add(
        "T12",
        "strict_construction_invariance",
        "strict",
        "top-level JSON fields",
        {
            "n_prespecified_pairs": int(strict["n_prespecified_pairs"]),
            "n_exact_invariance_failures": int(strict["n_exact_invariance_failures"]),
            "exact_length_subset_available": bool(strict["strict_exact_token_length_subset_available"]),
        },
        "scripts/audit_coling_strict_stimulus_pairs.py",
        "Frozen pairs preserve task semantics and typed source identities.",
        "No manipulation-purity or exact description-length-match claim.",
    )
    add(
        "T13",
        "small_n_outlier_stability",
        "sensitivity",
        "top-level JSON fields",
        {
            "n_model_axis_cells": int(sensitivity["n_model_axis_cells"]),
            "n_non_null_cells": int(sensitivity["n_non_null_full_interval_cells"]),
            "all_non_null_classes_preserved": bool(
                sensitivity["all_non_null_interval_classes_preserved_after_every_omission"]
            ),
            "largest_single_world_absolute_share": float(
                sensitivity["largest_single_world_absolute_share_across_cells"]
            ),
        },
        "scripts/build_coling_small_n_sensitivity.py",
        "No non-null tested cell is driven by one crossed world.",
        "Leave-one-world-out stability does not establish population or family generality.",
    )

    add(
        "T14",
        "deepseek_complete_two_token_measurement_gap",
        "deepseek_multitoken",
        "single summary row",
        {
            "n_rows": int(deepseek_multi["n_rows"]),
            "n_worlds": int(deepseek_multi["n_worlds"]),
            "binary_rate": float(deepseek_multi["full_sequence_binary_correct_rate"]),
            "typed_rate": float(deepseek_multi["full_sequence_typed_correct_rate"]),
            "hidden_rate": float(deepseek_multi["full_sequence_hidden_wrong_source_rate"]),
            "hidden_ci_low": float(deepseek_multi["full_sequence_hidden_ci_low"]),
            "hidden_ci_high": float(deepseek_multi["full_sequence_hidden_ci_high"]),
        },
        "scripts/build_stage71_deepseek_multitoken_audit.py",
        "The measurement gap survives summed two-token sequence scoring in the named DeepSeek checkpoint.",
        "This Qwen-backbone checkpoint is not independent-architecture or arbitrary-vocabulary evidence.",
    )
    add(
        "T15",
        "deepseek_full_sequence_topology_boundary",
        "deepseek_topology",
        "all three linguistic_axis rows",
        {
            axis: {
                "gamma": float(row["full_sequence_gamma"]),
                "ci_low": float(row["full_sequence_ci_low"]),
                "ci_high": float(row["full_sequence_ci_high"]),
            }
            for axis, row in deepseek_topology.items()
        },
        "scripts/build_stage71_deepseek_multitoken_audit.py",
        "Description order retains the focal Qwen direction, reference is unresolved, and negation/evidence reverses direction.",
        "Do not claim joint topology invariance across checkpoints or independent families.",
    )
    for trace_id, claim_slot, source_key, evidence, producer in (
        (
            "T16",
            "matched_instruct_base_single_token_topology_difference",
            "matched_single",
            matched_single,
            "scripts/build_stage60_independent_checkpoint_replication.py",
        ),
        (
            "T17",
            "matched_instruct_base_complete_sequence_topology_difference",
            "matched_multitoken",
            matched_multitoken,
            "scripts/build_stage61_multitoken_checkpoint_audit.py",
        ),
    ):
        add(
            trace_id,
            claim_slot,
            source_key,
            "all three linguistic_axis rows",
            {
                axis: {
                    "mean_instruct_minus_base": float(row["mean_gamma_instruct_minus_base"]),
                    "ci_low": float(row["bootstrap_ci_low"]),
                    "ci_high": float(row["bootstrap_ci_high"]),
                    "axis_pass": int(row["axis_pass"]),
                }
                for axis, row in evidence.items()
            },
            producer,
            "Matched prompts show checkpoint-level description and negation/evidence topology differences.",
            "The observational checkpoint contrast is not a causal effect of instruction tuning.",
        )

    add(
        "T18",
        "qwen_complete_sequence_topology",
        "qwen_topology",
        "all three linguistic_axis rows",
        {
            axis: {
                "gamma": float(row["mean_joint_minus_average_single"]),
                "ci_low": float(row["bootstrap_ci_low"]),
                "ci_high": float(row["bootstrap_ci_high"]),
                "axis_pass": int(row["axis_pass"]),
            }
            for axis, row in qwen_topology.items()
        },
        "scripts/build_coling_multitoken_audit.py",
        "Qwen complete-sequence topology supports description and negation/evidence but not reference form.",
        "This named-checkpoint result is not cross-model topology invariance.",
    )

    add(
        "T19",
        "qwen25_3b_complete_two_token_measurement_gap",
        "qwen3b_multitoken",
        "single summary row",
        {
            "n_rows": int(qwen3b_multi["n_rows"]),
            "n_worlds": int(qwen3b_multi["n_worlds"]),
            "binary_rate": float(qwen3b_multi["full_sequence_binary_correct_rate"]),
            "typed_rate": float(qwen3b_multi["full_sequence_typed_correct_rate"]),
            "hidden_rate": float(qwen3b_multi["full_sequence_hidden_wrong_source_rate"]),
            "hidden_ci_low": float(qwen3b_multi["full_sequence_hidden_ci_low"]),
            "hidden_ci_high": float(qwen3b_multi["full_sequence_hidden_ci_high"]),
        },
        "scripts/build_stage72_mistral_multitoken_audit.py",
        "The measurement gap survives summed two-token sequence scoring in Qwen2.5-3B-Instruct.",
        "This within-Qwen scale replication is not independent-family or causal scale evidence.",
    )
    add(
        "T20",
        "qwen25_3b_complete_sequence_topology",
        "qwen3b_topology",
        "all three linguistic_axis rows",
        {
            axis: {
                "gamma": float(row["full_sequence_gamma"]),
                "ci_low": float(row["full_sequence_ci_low"]),
                "ci_high": float(row["full_sequence_ci_high"]),
            }
            for axis, row in qwen3b_topology.items()
        },
        "scripts/build_stage72_mistral_multitoken_audit.py",
        "Description order is positive while reference and negation/evidence are unresolved in Qwen2.5-3B-Instruct.",
        "Do not infer a causal scale effect or complete topology invariance within Qwen.",
    )
    add(
        "T21",
        "mistral_complete_two_token_measurement_gap",
        "mistral_multitoken",
        "single summary row",
        {
            "n_rows": int(mistral_multi["n_rows"]),
            "n_worlds": int(mistral_multi["n_worlds"]),
            "binary_rate": float(mistral_multi["full_sequence_binary_correct_rate"]),
            "typed_rate": float(mistral_multi["full_sequence_typed_correct_rate"]),
            "hidden_rate": float(mistral_multi["full_sequence_hidden_wrong_source_rate"]),
            "hidden_ci_low": float(mistral_multi["full_sequence_hidden_ci_low"]),
            "hidden_ci_high": float(mistral_multi["full_sequence_hidden_ci_high"]),
        },
        "scripts/build_stage72_mistral_multitoken_audit.py",
        "The measurement gap survives summed two-token sequence scoring in Mistral-7B-Instruct-v0.3.",
        "One independent architecture checkpoint does not establish population-level family generality.",
    )
    add(
        "T22",
        "mistral_complete_sequence_topology_boundary",
        "mistral_topology",
        "all three linguistic_axis rows",
        {
            axis: {
                "gamma": float(row["full_sequence_gamma"]),
                "ci_low": float(row["full_sequence_ci_low"]),
                "ci_high": float(row["full_sequence_ci_high"]),
            }
            for axis, row in mistral_topology.items()
        },
        "scripts/build_stage72_mistral_multitoken_audit.py",
        "Mistral description and reference intervals include zero while negation/evidence is negative.",
        "Measurement replication does not imply topology invariance across architectures.",
    )
    add(
        "T23",
        "mistral_second_lexical_profile_measurement_gap",
        "mistral_lexical_b_multitoken",
        "single summary row",
        {
            "n_rows": int(mistral_lexical_b_multi["n_rows"]),
            "n_worlds": int(mistral_lexical_b_multi["n_worlds"]),
            "binary_rate": float(mistral_lexical_b_multi["full_sequence_binary_correct_rate"]),
            "typed_rate": float(mistral_lexical_b_multi["full_sequence_typed_correct_rate"]),
            "hidden_rate": float(mistral_lexical_b_multi["full_sequence_hidden_wrong_source_rate"]),
            "hidden_ci_low": float(mistral_lexical_b_multi["full_sequence_hidden_ci_low"]),
            "hidden_ci_high": float(mistral_lexical_b_multi["full_sequence_hidden_ci_high"]),
        },
        "scripts/build_stage72_mistral_multitoken_audit.py",
        "The Mistral measurement gap survives a second wordpiece-disjoint two-token vocabulary.",
        "Two frozen vocabularies do not establish arbitrary-vocabulary invariance.",
    )
    add(
        "T24",
        "mistral_second_lexical_profile_topology_boundary",
        "mistral_lexical_b_topology",
        "all three linguistic_axis rows",
        {
            axis: {
                "gamma": float(row["full_sequence_gamma"]),
                "ci_low": float(row["full_sequence_ci_low"]),
                "ci_high": float(row["full_sequence_ci_high"]),
            }
            for axis, row in mistral_lexical_b_topology.items()
        },
        "scripts/build_stage72_mistral_multitoken_audit.py",
        "Mistral profile B has positive description order, unresolved reference, and negative negation/evidence.",
        "The description-order change from profile A blocks vocabulary-invariant topology wording.",
    )
    add(
        "T25",
        "mistral_paired_lexical_profile_sensitivity",
        "mistral_lexical_profile_comparison",
        "single paired-profile summary row",
        {
            "profile_a_hidden_rate": float(mistral_lexical_comparison["profile_a_hidden_wrong_source_rate"]),
            "profile_b_hidden_rate": float(mistral_lexical_comparison["profile_b_hidden_wrong_source_rate"]),
            "profile_b_minus_a_hidden_rate": float(mistral_lexical_comparison["profile_b_minus_a_hidden_rate"]),
            "delta_ci_low": float(mistral_lexical_comparison["profile_delta_ci_low"]),
            "delta_ci_high": float(mistral_lexical_comparison["profile_delta_ci_high"]),
        },
        "scripts/build_stage74_mistral_lexical_profile_comparison.py",
        "The measurement gap is positive in both profiles but its magnitude is vocabulary-sensitive.",
        "Do not infer profile equivalence or arbitrary-vocabulary invariance.",
    )
    add(
        "T26",
        "wrong_source_positive_margin_robustness",
        "wrong_source_margin",
        "all seven checkpoint/profile rows at odds_ratio=1.5",
        {
            row["profile_key"]: {
                "robust_hidden_rate": float(row["robust_hidden_rate"]),
                "ci_low": float(row["ci_low"]),
                "ci_high": float(row["ci_high"]),
                "retention_given_original_hidden": float(
                    row["retention_given_original_hidden"]
                ),
            }
            for row in wrong_source_margin
        },
        "scripts/build_stage75_wrong_source_margin_audit.py",
        "At a fixed 1.5x odds margin, every tested checkpoint/profile retains a positive world-bootstrap lower bound for typed wrong-source capture.",
        "This is behavioral score separation in seven named profiles, not a pooled prevalence estimate or an internal causal mechanism.",
    )

    expected = {f"T{index:02d}" for index in range(1, 27)}
    if {row["trace_id"] for row in rows} != expected:
        raise ValueError("numeric trace registry is incomplete or has duplicate IDs")
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "numeric_trace_registry.csv"
    write_csv(csv_path, rows)
    decision = {
        "decision": "coling_internal_numeric_trace_registry_complete",
        "complete": True,
        "n_trace_groups": len(rows),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in sources.values()
        },
        "decision_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in decisions
        },
        "output_sha256": {csv_path.name: sha256(csv_path)},
        "paper_modified": False,
        "submission_package_created_inspected_or_modified": False,
    }
    decision_path = OUT / "numeric_trace_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# COLING internal numeric trace registry",
        "",
        "Every grouped number below resolves to one frozen source row or JSON field and the "
        "script that produced it. This registry is internal: it does not edit or compile the paper.",
        "",
        "| ID | Claim slot | Exact source selector | Producer |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['trace_id']} | {row['claim_slot']} | "
            f"`{row['source_path']} :: {row['source_selector']}` | `{row['producer_script']}` |"
        )
    lines.extend(
        [
            "",
            "## Use boundary",
            "",
            "Future manuscript integration should copy values only from this registry or its "
            "hashed upstream files, then preserve each row's allowed interpretation and forbidden "
            "extension. No LaTeX source or submission artifact was touched in generating it.",
        ]
    )
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
