#!/usr/bin/env python3
"""Build a bounded COLING claim/evidence matrix from frozen Stage 58--75 audits."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/coling2027/claim_evidence_matrix_20260930"
DOC = ROOT / "docs/research/coling2027_claim_evidence_synthesis_20260930.md"

MATRICES = (
    {
        "evidence_id": "q25_7b_instruct_single_independent",
        "model": "Qwen2.5-7B-Instruct",
        "checkpoint_comparison": "none",
        "scoring": "single_token_logprob",
        "n_worlds_expected": 40,
        "path": "results/coling2027/stage58_independent_topology_20260930/audit/stage58_independent_topology_matrix.csv",
        "mean_field": "mean_joint_minus_average_single",
        "n_field": "n_independent_worlds",
        "role_default": "confirmatory",
        "pass_field": "replication_pass",
    },
    {
        "evidence_id": "q25_7b_instruct_multitoken_independent",
        "model": "Qwen2.5-7B-Instruct",
        "checkpoint_comparison": "none",
        "scoring": "summed_sequence_logprob",
        "n_worlds_expected": 20,
        "path": "results/coling2027/multitoken_robustness_20260930/audit/multitoken_topology_matrix.csv",
        "mean_field": "mean_joint_minus_average_single",
        "n_field": "n_worlds",
        "role_default": "confirmatory",
        "pass_field": "axis_pass",
    },
    {
        "evidence_id": "q25_7b_base_single_independent",
        "model": "Qwen2.5-7B-Base",
        "checkpoint_comparison": "none",
        "scoring": "single_token_logprob",
        "n_worlds_expected": 40,
        "path": "results/coling2027/stage60_qwen25_base_independent_topology_20260930/audit/stage60_base_independent_topology_matrix.csv",
        "mean_field": "mean_joint_minus_average_single",
        "n_field": "n_independent_worlds",
        "pass_field": "axis_pass",
    },
    {
        "evidence_id": "q25_7b_instruct_minus_base_single",
        "model": "Qwen2.5-7B-Instruct minus Base",
        "checkpoint_comparison": "paired_same_prompt",
        "scoring": "single_token_logprob",
        "n_worlds_expected": 40,
        "path": "results/coling2027/stage60_qwen25_base_independent_topology_20260930/audit/stage60_paired_checkpoint_contrast.csv",
        "mean_field": "mean_gamma_instruct_minus_base",
        "n_field": "n_independent_worlds",
        "pass_field": "axis_pass",
    },
    {
        "evidence_id": "q25_7b_base_multitoken_independent",
        "model": "Qwen2.5-7B-Base",
        "checkpoint_comparison": "none",
        "scoring": "summed_sequence_logprob",
        "n_worlds_expected": 20,
        "path": "results/coling2027/stage61_qwen25_base_multitoken_20260930/audit/stage61_base_multitoken_topology_matrix.csv",
        "mean_field": "mean_joint_minus_average_single",
        "n_field": "n_independent_worlds",
        "pass_field": "axis_pass",
    },
    {
        "evidence_id": "q25_7b_instruct_minus_base_multitoken",
        "model": "Qwen2.5-7B-Instruct minus Base",
        "checkpoint_comparison": "paired_same_prompt",
        "scoring": "summed_sequence_logprob",
        "n_worlds_expected": 20,
        "path": "results/coling2027/stage61_qwen25_base_multitoken_20260930/audit/stage61_multitoken_paired_checkpoint_contrast.csv",
        "mean_field": "mean_gamma_instruct_minus_base",
        "n_field": "n_independent_worlds",
        "pass_field": "axis_pass",
    },
    {
        "evidence_id": "q25_3b_instruct_single_independent",
        "model": "Qwen2.5-3B-Instruct",
        "checkpoint_comparison": "none",
        "scoring": "single_token_logprob",
        "n_worlds_expected": 40,
        "path": "results/coling2027/stage62_qwen25_3b_scale_replication_20260930/audit/stage62_qwen25_3b_topology_matrix.csv",
        "mean_field": "mean_joint_minus_average_single",
        "n_field": "n_independent_worlds",
        "pass_field": "axis_pass",
    },
    {
        "evidence_id": "q3_06b_single_independent",
        "model": "Qwen3-0.6B",
        "checkpoint_comparison": "none",
        "scoring": "single_token_logprob",
        "n_worlds_expected": 40,
        "path": "results/coling2027/stage63_qwen3_06b_generation_boundary_20260930/audit/stage63_qwen3_06b_topology_matrix.csv",
        "mean_field": "mean_joint_minus_average_single",
        "n_field": "n_independent_worlds",
        "pass_field": "axis_pass",
    },
    {
        "evidence_id": "llama32_3b_instruct_single_independent",
        "model": "Llama-3.2-3B-Instruct",
        "checkpoint_comparison": "none",
        "scoring": "single_token_logprob",
        "n_worlds_expected": 40,
        "path": "results/coling2027/stage65_llama32_3b_cross_family_20260930/audit/stage65_llama32_3b_topology_matrix.csv",
        "mean_field": "mean_joint_minus_average_single",
        "n_field": "n_independent_worlds",
        "pass_field": "primary_cross_family_pass",
        "p_field": "sign_flip_p",
        "p_type": "preregistered_primary_one_sided_or_diagnostic_two_sided_sign_flip",
    },
)

DECISIONS = (
    "results/coling2027/stage58_independent_topology_20260930/audit/stage58_independent_topology_decision.json",
    "results/coling2027/multitoken_robustness_20260930/audit/multitoken_decision.json",
    "results/coling2027/stage60_qwen25_base_independent_topology_20260930/audit/stage60_independent_checkpoint_decision.json",
    "results/coling2027/stage61_qwen25_base_multitoken_20260930/audit/stage61_multitoken_checkpoint_decision.json",
    "results/coling2027/stage62_qwen25_3b_scale_replication_20260930/audit/stage62_qwen25_3b_scale_replication_decision.json",
    "results/coling2027/stage63_qwen3_06b_generation_boundary_20260930/audit/stage63_qwen3_06b_generation_boundary_decision.json",
    "results/coling2027/accuracy_source_identifiability_extension_20260930/accuracy_source_extension_decision.json",
    "results/coling2027/stage65_llama32_3b_cross_family_20260930/audit/stage65_llama32_3b_cross_family_decision.json",
    "results/coling2027/stage65_llama32_3b_cross_family_20260930/source_identifiability/stage65_llama32_source_decision.json",
    "results/coling2027/strict_stimulus_audit_20260930/strict_stimulus_decision.json",
    "results/coling2027/small_n_outlier_sensitivity_20260930/small_n_sensitivity_decision.json",
    "results/coling2027/lexical_prior_debias_20260930/lexical_prior_debias_decision.json",
    "results/coling2027/stage66_balanced_answer_labels_20260930/audit/balanced_answer_label_decision.json",
    "results/coling2027/stage67_llama32_balanced_answer_labels_20261001/audit/balanced_answer_label_decision.json",
    "results/coling2027/stage67_cross_family_balanced_comparison_20261001/cross_family_balanced_decision.json",
    "results/coling2027/stage68_balanced_source_identifiability_20261001/balanced_source_identifiability_decision.json",
    "results/coling2027/stage69_query_aligned_control_20261001/audit_qwen_frozen_manifest/query_aligned_control_decision.json",
    "results/coling2027/stage70_llama_multitoken_20261001/audit/stage70_decision.json",
    "results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_decision.json",
    "results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_decision.json",
    "results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_decision.json",
    "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_decision.json",
    "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_lexical_profile_decision.json",
    "results/coling2027/stage75_wrong_source_margin_20261001/stage75_decision.json",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boolean(value: str | int | bool | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def load_axis_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    output: list[dict[str, object]] = []
    hashes: dict[str, str] = {}
    for spec in MATRICES:
        path = ROOT / str(spec["path"])
        hashes[str(spec["path"])] = sha256(path)
        rows = read_csv(path)
        if len(rows) != 3:
            raise ValueError(f"{path}: expected three linguistic axes, got {len(rows)}")
        for row in rows:
            n_worlds = int(row[str(spec["n_field"])])
            if n_worlds != int(spec["n_worlds_expected"]):
                raise ValueError(f"{path}: expected {spec['n_worlds_expected']} worlds")
            role = row.get("axis_role") or str(spec.get("role_default", "descriptive"))
            gate_pass = boolean(row.get(str(spec["pass_field"]), "0"))
            output.append(
                {
                    "evidence_id": spec["evidence_id"],
                    "model_or_contrast": spec["model"],
                    "checkpoint_comparison": spec["checkpoint_comparison"],
                    "scoring": spec["scoring"],
                    "world_set": "item_disjoint_independent",
                    "n_worlds": n_worlds,
                    "linguistic_axis": row["linguistic_axis"],
                    "analysis_role": role,
                    "estimand": (
                        "query-specified queried-belief log probability minus strongest typed "
                        "competitor; joint topology effect minus mean single-topology effect"
                    ),
                    "effect_kind": (
                        "paired_gamma_difference"
                        if spec["checkpoint_comparison"] == "paired_same_prompt"
                        else "gamma"
                    ),
                    "mean_effect": float(row[str(spec["mean_field"])]),
                    "ci_low": float(row["bootstrap_ci_low"]),
                    "ci_high": float(row["bootstrap_ci_high"]),
                    "holm_adjusted_p": row.get("holm_adjusted_p", ""),
                    "inference_p_value": row.get(
                        str(spec.get("p_field", "holm_adjusted_p")), ""
                    ),
                    "inference_p_value_type": spec.get(
                        "p_type", "holm_adjusted_directional_sign_flip"
                    ),
                    "mean_1024": float(
                        row.get("mean_1024", row.get("interaction_1024", "nan"))
                    ),
                    "mean_2048": float(
                        row.get("mean_2048", row.get("interaction_2048", "nan"))
                    ),
                    "length_direction_stable": int(row["length_direction_stable"]),
                    "gate_pass": int(gate_pass),
                    "source_path": str(spec["path"]),
                }
            )
    return output, hashes


def load_source_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    extended_path = ROOT / (
        "results/coling2027/accuracy_source_identifiability_extension_20260930/"
        "accuracy_source_extended_summary.csv"
    )
    qwen3_path = ROOT / (
        "results/coling2027/stage63_qwen3_06b_generation_boundary_20260930/audit/"
        "stage63_qwen3_source_identifiability_diagnostic.csv"
    )
    llama_path = ROOT / (
        "results/coling2027/stage65_llama32_3b_cross_family_20260930/"
        "source_identifiability/stage65_llama32_source_summary.csv"
    )
    hashes = {
        str(extended_path.relative_to(ROOT)): sha256(extended_path),
        str(qwen3_path.relative_to(ROOT)): sha256(qwen3_path),
        str(llama_path.relative_to(ROOT)): sha256(llama_path),
    }
    rows = read_csv(extended_path) + read_csv(qwen3_path) + read_csv(llama_path)
    output: list[dict[str, object]] = []
    for row in rows:
        output.append(
            {
                "dataset": row["dataset"],
                "checkpoint": row["checkpoint"],
                "scoring": row["scoring"],
                "analysis_role": row.get("analysis_role") or "frozen_primary_or_extension",
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "binary_correct_rate": float(row["binary_correct_rate"]),
                "typed_correct_rate": float(row["typed_correct_rate"]),
                "hidden_wrong_source_rate": float(row["hidden_wrong_source_rate"]),
                "hidden_ci_low": float(row["cluster_bootstrap_ci_low"]),
                "hidden_ci_high": float(row["cluster_bootstrap_ci_high"]),
                "tie_excluded_ci_low": float(
                    row["tie_excluded_cluster_bootstrap_ci_low"]
                ),
                "tie_excluded_ci_high": float(
                    row["tie_excluded_cluster_bootstrap_ci_high"]
                ),
                "hidden_given_binary_correct_rate": float(
                    row["hidden_given_binary_correct_rate"]
                ),
                "other_agent_capture_n": int(row["hidden_winner_other_agent_n"]),
                "object_distractor_capture_n": int(
                    row["hidden_winner_object_distractor_n"]
                ),
                "input_sha256": row["input_sha256"],
            }
        )
    return output, hashes


def load_lexical_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    path = ROOT / (
        "results/coling2027/lexical_prior_debias_20260930/"
        "lexical_debias_summary.csv"
    )
    hashes = {str(path.relative_to(ROOT)): sha256(path)}
    output: list[dict[str, object]] = []
    for row in read_csv(path):
        output.append(
            {
                "model": row["model"],
                "analysis_role": "post_hoc_robustness_diagnostic",
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "n_answer_tokens": int(row["n_answer_tokens"]),
                "raw_hidden_wrong_source_rate": float(
                    row["raw_hidden_wrong_source_rate"]
                ),
                "adjusted_hidden_wrong_source_rate": float(
                    row["adjusted_hidden_wrong_source_rate"]
                ),
                "adjusted_hidden_ci_low": float(row["adjusted_hidden_ci_low"]),
                "adjusted_hidden_ci_high": float(row["adjusted_hidden_ci_high"]),
                "adjusted_minus_raw_hidden_rate": float(
                    row["adjusted_minus_raw_hidden_rate"]
                ),
                "adjusted_minus_raw_ci_low": float(
                    row["adjusted_minus_raw_ci_low"]
                ),
                "adjusted_minus_raw_ci_high": float(
                    row["adjusted_minus_raw_ci_high"]
                ),
                "minimum_design_condition_number": float(
                    row["minimum_design_condition_number"]
                ),
                "maximum_design_condition_number": float(
                    row["maximum_design_condition_number"]
                ),
                "method": (
                    "leave-one-world-out additive typed-role plus lexical-token model; "
                    "subtract token component only"
                ),
            }
        )
    return output, hashes


def load_balanced_label_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    path = ROOT / (
        "results/coling2027/stage68_balanced_source_identifiability_20261001/"
        "balanced_accuracy_source_summary.csv"
    )
    rows = read_csv(path)
    output: list[dict[str, object]] = []
    for row in rows:
        output.append(
            {
                "model": row["model"],
                "analysis_role": "prospective_exact_answer_label_balance",
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "n_label_rotations": int(row["n_label_rotations"]),
                "binary_correct_rate": float(row["binary_correct_rate"]),
                "typed_correct_rate": float(row["typed_correct_rate"]),
                "hidden_wrong_source_rate": float(row["hidden_wrong_source_rate"]),
                "hidden_ci_low": float(row["hidden_world_bootstrap_ci_low"]),
                "hidden_ci_high": float(row["hidden_world_bootstrap_ci_high"]),
                "hidden_given_binary_correct_rate": float(
                    row["hidden_given_binary_correct_rate"]
                ),
                "primary_measurement_gate_pass": int(
                    boolean(row["primary_measurement_gate_pass"])
                ),
                "design": "exact cyclic answer-token-by-typed-role balance",
            }
        )
    return output, {str(path.relative_to(ROOT)): sha256(path)}


def load_query_aligned_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    path = ROOT / (
        "results/coling2027/stage69_query_aligned_control_20261001/"
        "audit_qwen_frozen_manifest/query_aligned_source_summary.csv"
    )
    output: list[dict[str, object]] = []
    for row in read_csv(path):
        output.append(
            {
                "model": row["model"],
                "analysis_role": "prespecified_query_aligned_source_control",
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "aligned_binary_correct_rate": float(row["aligned_binary_correct_rate"]),
                "aligned_typed_correct_rate": float(row["aligned_typed_correct_rate"]),
                "aligned_hidden_wrong_source_rate": float(
                    row["aligned_hidden_wrong_source_rate"]
                ),
                "aligned_hidden_ci_low": float(row["aligned_hidden_ci_low"]),
                "aligned_hidden_ci_high": float(row["aligned_hidden_ci_high"]),
                "conflict_hidden_wrong_source_rate": float(
                    row["conflict_hidden_wrong_source_rate"]
                ),
                "conflict_minus_aligned_hidden_rate": float(
                    row["conflict_minus_aligned_hidden_rate"]
                ),
                "delta_ci_low": float(row["delta_ci_low"]),
                "delta_ci_high": float(row["delta_ci_high"]),
                "holm_adjusted_p": float(row["holm_adjusted_p"]),
                "aligned_gap_pass": int(boolean(row["aligned_gap_pass"])),
                "conflict_amplification_pass": int(
                    boolean(row["conflict_amplification_pass"])
                ),
                "design": (
                    "same frozen worlds, stories, candidates, topology, lengths, and cyclic "
                    "label rotations; instruction target changed from other_agent to "
                    "queried_belief"
                ),
            }
        )
    return output, {str(path.relative_to(ROOT)): sha256(path)}


def load_llama_multitoken_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    path = ROOT / (
        "results/coling2027/stage70_llama_multitoken_20261001/"
        "audit/stage70_source_summary.csv"
    )
    rows = read_csv(path)
    output: list[dict[str, object]] = []
    for row in rows:
        output.append(
            {
                "model": row["model"],
                "analysis_role": "prespecified_complete_two_token_sequence_gate",
                "n_rows": int(row["n_rows"]),
                "n_worlds": int(row["n_worlds"]),
                "binary_correct_rate": float(row["full_sequence_binary_correct_rate"]),
                "typed_correct_rate": float(row["full_sequence_typed_correct_rate"]),
                "hidden_wrong_source_rate": float(
                    row["full_sequence_hidden_wrong_source_rate"]
                ),
                "hidden_ci_low": float(row["full_sequence_hidden_ci_low"]),
                "hidden_ci_high": float(row["full_sequence_hidden_ci_high"]),
                "matched_single_hidden_wrong_source_rate": float(
                    row["matched_single_hidden_wrong_source_rate"]
                ),
                "full_minus_single_hidden_rate": float(
                    row["full_minus_single_hidden_rate"]
                ),
                "delta_ci_low": float(row["delta_ci_low"]),
                "delta_ci_high": float(row["delta_ci_high"]),
                "two_sided_sign_flip_p": float(row["two_sided_sign_flip_p"]),
                "primary_gap_pass": int(boolean(row["primary_gap_pass"])),
                "design": (
                    "four distinct equal-length two-token candidates scored by summed "
                    "autoregressive sequence log probability"
                ),
            }
        )
    return output, {str(path.relative_to(ROOT)): sha256(path)}


def load_deepseek_multitoken_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    summary_path = ROOT / (
        "results/coling2027/stage71_deepseek_multitoken_20261001/"
        "audit/stage71_source_summary.csv"
    )
    topology_path = ROOT / (
        "results/coling2027/stage71_deepseek_multitoken_20261001/"
        "audit/stage71_topology_diagnostic.csv"
    )
    summary = read_csv(summary_path)
    if len(summary) != 1:
        raise ValueError(f"{summary_path}: expected one summary row")
    topology = {row["linguistic_axis"]: row for row in read_csv(topology_path)}
    if set(topology) != {
        "description_order",
        "coreference_pronoun_ambiguity",
        "negation_evidential_wording",
    }:
        raise ValueError(f"{topology_path}: incomplete topology axes")
    row = summary[0]
    output = [
        {
            "model": row["model"],
            "analysis_role": "prespecified_named_checkpoint_complete_sequence_replication",
            "n_rows": int(row["n_rows"]),
            "n_worlds": int(row["n_worlds"]),
            "binary_correct_rate": float(row["full_sequence_binary_correct_rate"]),
            "typed_correct_rate": float(row["full_sequence_typed_correct_rate"]),
            "hidden_wrong_source_rate": float(row["full_sequence_hidden_wrong_source_rate"]),
            "hidden_ci_low": float(row["full_sequence_hidden_ci_low"]),
            "hidden_ci_high": float(row["full_sequence_hidden_ci_high"]),
            "primary_gap_pass": int(boolean(row["primary_gap_pass"])),
            "description_gamma": float(topology["description_order"]["full_sequence_gamma"]),
            "description_ci_low": float(topology["description_order"]["full_sequence_ci_low"]),
            "description_ci_high": float(topology["description_order"]["full_sequence_ci_high"]),
            "reference_gamma": float(topology["coreference_pronoun_ambiguity"]["full_sequence_gamma"]),
            "reference_ci_low": float(topology["coreference_pronoun_ambiguity"]["full_sequence_ci_low"]),
            "reference_ci_high": float(topology["coreference_pronoun_ambiguity"]["full_sequence_ci_high"]),
            "negation_gamma": float(topology["negation_evidential_wording"]["full_sequence_gamma"]),
            "negation_ci_low": float(topology["negation_evidential_wording"]["full_sequence_ci_low"]),
            "negation_ci_high": float(topology["negation_evidential_wording"]["full_sequence_ci_high"]),
            "architecture_boundary": "Qwen-family backbone and tokenizer",
            "design": (
                "four distinct equal-length two-token candidates scored by summed "
                "autoregressive sequence log probability"
            ),
        }
    ]
    return output, {
        str(summary_path.relative_to(ROOT)): sha256(summary_path),
        str(topology_path.relative_to(ROOT)): sha256(topology_path),
    }


def load_named_checkpoint_multitoken_evidence(
    *,
    stage: str,
    directory: str,
    expected_model: str,
    analysis_role: str,
    architecture_boundary: str,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Load a frozen complete-sequence source/topology audit for one named checkpoint."""
    summary_path = ROOT / directory / "audit" / f"{stage}_source_summary.csv"
    topology_path = ROOT / directory / "audit" / f"{stage}_topology_diagnostic.csv"
    summary = read_csv(summary_path)
    if len(summary) != 1:
        raise ValueError(f"{summary_path}: expected one summary row")
    row = summary[0]
    if row["model"] != expected_model:
        raise ValueError(f"{summary_path}: expected model {expected_model!r}")
    topology = {item["linguistic_axis"]: item for item in read_csv(topology_path)}
    expected_axes = {
        "description_order",
        "coreference_pronoun_ambiguity",
        "negation_evidential_wording",
    }
    if set(topology) != expected_axes:
        raise ValueError(f"{topology_path}: incomplete topology axes")
    output = [
        {
            "model": row["model"],
            "analysis_role": analysis_role,
            "n_rows": int(row["n_rows"]),
            "n_worlds": int(row["n_worlds"]),
            "binary_correct_rate": float(row["full_sequence_binary_correct_rate"]),
            "typed_correct_rate": float(row["full_sequence_typed_correct_rate"]),
            "hidden_wrong_source_rate": float(row["full_sequence_hidden_wrong_source_rate"]),
            "hidden_ci_low": float(row["full_sequence_hidden_ci_low"]),
            "hidden_ci_high": float(row["full_sequence_hidden_ci_high"]),
            "primary_gap_pass": int(boolean(row["primary_gap_pass"])),
            "description_gamma": float(topology["description_order"]["full_sequence_gamma"]),
            "description_ci_low": float(topology["description_order"]["full_sequence_ci_low"]),
            "description_ci_high": float(topology["description_order"]["full_sequence_ci_high"]),
            "reference_gamma": float(topology["coreference_pronoun_ambiguity"]["full_sequence_gamma"]),
            "reference_ci_low": float(topology["coreference_pronoun_ambiguity"]["full_sequence_ci_low"]),
            "reference_ci_high": float(topology["coreference_pronoun_ambiguity"]["full_sequence_ci_high"]),
            "negation_gamma": float(topology["negation_evidential_wording"]["full_sequence_gamma"]),
            "negation_ci_low": float(topology["negation_evidential_wording"]["full_sequence_ci_low"]),
            "negation_ci_high": float(topology["negation_evidential_wording"]["full_sequence_ci_high"]),
            "architecture_boundary": architecture_boundary,
            "design": (
                "four distinct equal-length two-token candidates scored by summed "
                "autoregressive sequence log probability"
            ),
        }
    ]
    return output, {
        str(summary_path.relative_to(ROOT)): sha256(summary_path),
        str(topology_path.relative_to(ROOT)): sha256(topology_path),
    }


def load_mistral_lexical_profile_comparison() -> tuple[dict[str, object], dict[str, str]]:
    path = ROOT / (
        "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/"
        "stage74_lexical_profile_comparison.csv"
    )
    rows = read_csv(path)
    if len(rows) != 1:
        raise ValueError(f"{path}: expected one comparison row")
    row = rows[0]
    output = {
        "profile_a_hidden_wrong_source_rate": float(row["profile_a_hidden_wrong_source_rate"]),
        "profile_b_hidden_wrong_source_rate": float(row["profile_b_hidden_wrong_source_rate"]),
        "profile_b_hidden_ci_low": float(row["profile_b_hidden_ci_low"]),
        "profile_b_hidden_ci_high": float(row["profile_b_hidden_ci_high"]),
        "profile_b_minus_a_hidden_rate": float(row["profile_b_minus_a_hidden_rate"]),
        "profile_delta_ci_low": float(row["profile_delta_ci_low"]),
        "profile_delta_ci_high": float(row["profile_delta_ci_high"]),
        "second_profile_replication_pass": int(row["second_profile_replication_pass"]),
        "profile_delta_ci_includes_zero": int(row["profile_delta_ci_includes_zero"]),
    }
    return output, {str(path.relative_to(ROOT)): sha256(path)}


def load_wrong_source_margin_evidence() -> tuple[list[dict[str, object]], dict[str, str]]:
    path = ROOT / (
        "results/coling2027/stage75_wrong_source_margin_20261001/"
        "primary_margin_status.csv"
    )
    rows = read_csv(path)
    if len(rows) != 7 or any(float(row["odds_ratio"]) != 1.5 for row in rows):
        raise ValueError(f"{path}: expected seven rows at the frozen 1.5x odds margin")
    output = [
        {
            "profile_key": row["profile_key"],
            "checkpoint_profile": row["checkpoint_profile"],
            "architecture_family": row["architecture_family"],
            "odds_ratio": float(row["odds_ratio"]),
            "n_rows": int(row["n_rows"]),
            "n_worlds": int(row["n_worlds"]),
            "robust_hidden_rate": float(row["robust_hidden_rate"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
            "retention_given_original_hidden": float(
                row["retention_given_original_hidden"]
            ),
            "primary_status": row["primary_status"],
        }
        for row in rows
    ]
    return output, {str(path.relative_to(ROOT)): sha256(path)}


def index_axis(rows: list[dict[str, object]]) -> dict[tuple[str, str], dict[str, object]]:
    return {
        (str(row["evidence_id"]), str(row["linguistic_axis"])): row for row in rows
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    axis_rows, input_hashes = load_axis_evidence()
    source_rows, source_hashes = load_source_evidence()
    input_hashes.update(source_hashes)
    lexical_rows, lexical_hashes = load_lexical_evidence()
    input_hashes.update(lexical_hashes)
    balanced_rows, balanced_hashes = load_balanced_label_evidence()
    input_hashes.update(balanced_hashes)
    query_aligned_rows, query_aligned_hashes = load_query_aligned_evidence()
    input_hashes.update(query_aligned_hashes)
    llama_multitoken_rows, llama_multitoken_hashes = load_llama_multitoken_evidence()
    input_hashes.update(llama_multitoken_hashes)
    deepseek_multitoken_rows, deepseek_multitoken_hashes = load_deepseek_multitoken_evidence()
    input_hashes.update(deepseek_multitoken_hashes)
    mistral_multitoken_rows, mistral_multitoken_hashes = load_named_checkpoint_multitoken_evidence(
        stage="stage72",
        directory="results/coling2027/stage72_mistral_multitoken_20261001",
        expected_model="Mistral-7B-Instruct-v0.3",
        analysis_role="prespecified_independent_architecture_complete_sequence_replication",
        architecture_boundary="independent Mistral architecture and tokenizer",
    )
    input_hashes.update(mistral_multitoken_hashes)
    qwen3b_multitoken_rows, qwen3b_multitoken_hashes = load_named_checkpoint_multitoken_evidence(
        stage="stage73",
        directory="results/coling2027/stage73_qwen25_3b_multitoken_20261001",
        expected_model="Qwen2.5-3B-Instruct",
        analysis_role="prespecified_within_qwen_scale_complete_sequence_replication",
        architecture_boundary="within-Qwen scale/checkpoint replication",
    )
    input_hashes.update(qwen3b_multitoken_hashes)
    mistral_lexical_b_rows, mistral_lexical_b_hashes = load_named_checkpoint_multitoken_evidence(
        stage="stage74",
        directory="results/coling2027/stage74_mistral_lexical_profile_20261001",
        expected_model="Mistral-7B-Instruct-v0.3",
        analysis_role="prespecified_second_lexical_profile_complete_sequence_replication",
        architecture_boundary="within-Mistral wordpiece-disjoint candidate-vocabulary ablation",
    )
    input_hashes.update(mistral_lexical_b_hashes)
    mistral_lexical_comparison, mistral_lexical_comparison_hashes = (
        load_mistral_lexical_profile_comparison()
    )
    input_hashes.update(mistral_lexical_comparison_hashes)
    wrong_source_margin_rows, wrong_source_margin_hashes = load_wrong_source_margin_evidence()
    input_hashes.update(wrong_source_margin_hashes)
    decision_payloads: dict[str, dict[str, object]] = {}
    for relative in DECISIONS:
        path = ROOT / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        decision_payloads[relative] = payload
        input_hashes[relative] = sha256(path)
    decisions_complete = all(bool(payload.get("complete")) for payload in decision_payloads.values())

    axis = index_axis(axis_rows)
    qwen_description_targets = (
        "q25_7b_instruct_single_independent",
        "q25_7b_instruct_multitoken_independent",
        "q25_3b_instruct_single_independent",
        "q3_06b_single_independent",
    )
    description_qwen_transport = all(
        bool(axis[(evidence, "description_order")]["gate_pass"])
        and float(axis[(evidence, "description_order")]["ci_low"]) > 0
        for evidence in qwen_description_targets
    )
    llama_description_transport = (
        bool(
            axis[("llama32_3b_instruct_single_independent", "description_order")][
                "gate_pass"
            ]
        )
        and float(
            axis[("llama32_3b_instruct_single_independent", "description_order")][
                "ci_low"
            ]
        )
        > 0
    )
    description_cross_family_transport = (
        description_qwen_transport and llama_description_transport
    )
    paired_targets = (
        "q25_7b_instruct_minus_base_single",
        "q25_7b_instruct_minus_base_multitoken",
    )
    paired_checkpoint_difference = all(
        bool(axis[(evidence, linguistic_axis)]["gate_pass"])
        for evidence in paired_targets
        for linguistic_axis in ("description_order", "negation_evidential_wording")
    )
    negation_transport = (
        bool(axis[("q25_3b_instruct_single_independent", "negation_evidential_wording")]["gate_pass"])
        and float(axis[("q3_06b_single_independent", "negation_evidential_wording")]["ci_low"]) > 0
    )
    reference_universal_null = not (
        float(axis[("q3_06b_single_independent", "coreference_pronoun_ambiguity")]["ci_high"])
        < 0
    )
    source_gap_all_settings = (
        len(source_rows) == 9
        and all(float(row["hidden_ci_low"]) > 0 for row in source_rows)
        and all(float(row["tie_excluded_ci_low"]) > 0 for row in source_rows)
    )
    strict_decision = decision_payloads[
        "results/coling2027/strict_stimulus_audit_20260930/strict_stimulus_decision.json"
    ]
    sensitivity_decision = decision_payloads[
        "results/coling2027/small_n_outlier_sensitivity_20260930/small_n_sensitivity_decision.json"
    ]
    strict_task_invariance = (
        strict_decision.get("decision") == "strict_task_invariance_pass"
        and int(strict_decision.get("n_prespecified_pairs", 0)) == 720
        and int(strict_decision.get("n_exact_invariance_failures", -1)) == 0
    )
    exact_description_length_subset = bool(
        strict_decision.get("strict_exact_token_length_subset_available")
    )
    single_world_omission_stability = bool(
        sensitivity_decision.get(
            "all_non_null_interval_classes_preserved_after_every_omission"
        )
    )
    lexical_decision = decision_payloads[
        "results/coling2027/lexical_prior_debias_20260930/"
        "lexical_prior_debias_decision.json"
    ]
    lexical_source_gap_survives = (
        lexical_decision.get("decision")
        == "typed_source_gap_survives_loo_lexical_prior_debias"
        and bool(
            lexical_decision.get(
                "all_adjusted_hidden_gap_world_ci_lower_bounds_positive"
            )
        )
        and len(lexical_rows) == 4
        and all(float(row["adjusted_hidden_ci_low"]) > 0 for row in lexical_rows)
        and all(
            float(row["adjusted_minus_raw_ci_low"]) <= 0
            <= float(row["adjusted_minus_raw_ci_high"])
            for row in lexical_rows
        )
    )
    balanced_label_two_checkpoint_replication = (
        len(balanced_rows) == 2
        and {str(row["model"]) for row in balanced_rows}
        == {"Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct"}
        and all(int(row["n_rows"]) == 11520 for row in balanced_rows)
        and all(int(row["n_worlds"]) == 40 for row in balanced_rows)
        and all(int(row["n_label_rotations"]) == 8 for row in balanced_rows)
        and all(bool(row["primary_measurement_gate_pass"]) for row in balanced_rows)
        and all(float(row["hidden_ci_low"]) > 0 for row in balanced_rows)
    )
    query_aligned_two_checkpoint_replication = (
        len(query_aligned_rows) == 2
        and {str(row["model"]) for row in query_aligned_rows}
        == {"Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct"}
        and all(int(row["n_rows"]) == 11520 for row in query_aligned_rows)
        and all(int(row["n_worlds"]) == 40 for row in query_aligned_rows)
        and all(bool(row["aligned_gap_pass"]) for row in query_aligned_rows)
        and all(float(row["aligned_hidden_ci_low"]) > 0 for row in query_aligned_rows)
    )
    conflict_amplification_models = tuple(
        str(row["model"])
        for row in query_aligned_rows
        if bool(row["conflict_amplification_pass"])
    )
    llama_multitoken_measurement_replication = (
        len(llama_multitoken_rows) == 1
        and str(llama_multitoken_rows[0]["model"]) == "Llama-3.2-3B-Instruct"
        and int(llama_multitoken_rows[0]["n_rows"]) == 720
        and int(llama_multitoken_rows[0]["n_worlds"]) == 20
        and bool(llama_multitoken_rows[0]["primary_gap_pass"])
        and float(llama_multitoken_rows[0]["hidden_ci_low"]) > 0
    )
    deepseek_multitoken_measurement_replication = (
        len(deepseek_multitoken_rows) == 1
        and str(deepseek_multitoken_rows[0]["model"]) == "DeepSeek-R1-Distill-Qwen-7B"
        and int(deepseek_multitoken_rows[0]["n_rows"]) == 720
        and int(deepseek_multitoken_rows[0]["n_worlds"]) == 20
        and bool(deepseek_multitoken_rows[0]["primary_gap_pass"])
        and float(deepseek_multitoken_rows[0]["hidden_ci_low"]) > 0
    )
    mistral_multitoken_measurement_replication = (
        len(mistral_multitoken_rows) == 1
        and str(mistral_multitoken_rows[0]["model"]) == "Mistral-7B-Instruct-v0.3"
        and int(mistral_multitoken_rows[0]["n_rows"]) == 720
        and int(mistral_multitoken_rows[0]["n_worlds"]) == 20
        and bool(mistral_multitoken_rows[0]["primary_gap_pass"])
        and float(mistral_multitoken_rows[0]["hidden_ci_low"]) > 0
    )
    qwen3b_multitoken_measurement_replication = (
        len(qwen3b_multitoken_rows) == 1
        and str(qwen3b_multitoken_rows[0]["model"]) == "Qwen2.5-3B-Instruct"
        and int(qwen3b_multitoken_rows[0]["n_rows"]) == 720
        and int(qwen3b_multitoken_rows[0]["n_worlds"]) == 20
        and bool(qwen3b_multitoken_rows[0]["primary_gap_pass"])
        and float(qwen3b_multitoken_rows[0]["hidden_ci_low"]) > 0
    )
    mistral_second_lexical_profile_replication = (
        len(mistral_lexical_b_rows) == 1
        and str(mistral_lexical_b_rows[0]["model"]) == "Mistral-7B-Instruct-v0.3"
        and int(mistral_lexical_b_rows[0]["n_rows"]) == 720
        and int(mistral_lexical_b_rows[0]["n_worlds"]) == 20
        and bool(mistral_lexical_b_rows[0]["primary_gap_pass"])
        and float(mistral_lexical_b_rows[0]["hidden_ci_low"]) > 0
        and bool(mistral_lexical_comparison["second_profile_replication_pass"])
    )
    mistral_gap_magnitude_vocabulary_sensitive = (
        float(mistral_lexical_comparison["profile_delta_ci_low"]) > 0
        and not bool(mistral_lexical_comparison["profile_delta_ci_includes_zero"])
    )

    claim_rows = [
        {
            "claim_id": "C1_description_order_transport",
            "claim": (
                "Description order changes typed answer-interface topology across the tested "
                "Qwen Instruct checkpoints and transports to Llama-3.2-3B-Instruct."
            ),
            "status": (
                "supported_within_qwen_lineage_cross_family_failed"
                if description_qwen_transport and not description_cross_family_transport
                else "cross_family_supported"
                if description_cross_family_transport
                else "not_supported"
            ),
            "evidence_grade": "moderate_qwen_lineage_with_direct_llama_boundary",
            "direct_support": ";".join(qwen_description_targets),
            "counterevidence_or_limit": (
                "Llama-3.2-3B-Instruct is null overall with opposite length-block directions; "
                "Qwen2.5-7B Base full-sequence gate also failed, and the complete-sequence "
                "description interval includes zero in the tested Mistral checkpoint."
            ),
            "allowed_wording": (
                "Description order changes behavioral typed arbitration across the tested "
                "Qwen Instruct checkpoints but does not transport to the tested Llama checkpoint."
            ),
            "forbidden_wording": "Cross-family transport or universal psycholinguistic law.",
        },
        {
            "claim_id": "C2_negation_evidence_transport",
            "claim": "Negation/evidential wording has a stable positive topology effect.",
            "status": "contradicted_checkpoint_sensitive" if not negation_transport else "supported",
            "evidence_grade": "contradicted_outside_qwen25_7b_instruct",
            "direct_support": (
                "q25_7b_instruct_single_independent;"
                "q25_7b_instruct_multitoken_independent"
            ),
            "counterevidence_or_limit": (
                "Qwen2.5-3B is unresolved; Qwen3-0.6B, Llama-3.2-3B, and Mistral-7B are "
                "negative in at least one tested interface; Base is null/negative."
            ),
            "allowed_wording": "A Qwen2.5-7B-Instruct-specific effect and checkpoint boundary.",
            "forbidden_wording": "Stable language-form effect across checkpoints.",
        },
        {
            "claim_id": "C3_reference_form_null",
            "claim": "Reference form is a stable null/control axis.",
            "status": (
                "not_supported_checkpoint_sensitive"
                if not reference_universal_null
                else "supported"
            ),
            "evidence_grade": "contradicted_by_qwen3_06b",
            "direct_support": "Null intervals in Qwen2.5-7B and Qwen2.5-3B settings.",
            "counterevidence_or_limit": (
                "Qwen3-0.6B has a clearly negative interval; Mistral is unresolved under "
                "complete-sequence scoring."
            ),
            "allowed_wording": "Reference form is null in the tested Qwen2.5 settings.",
            "forbidden_wording": "Universal negative control or evidence for equivalence.",
        },
        {
            "claim_id": "C4_matched_checkpoint_difference",
            "claim": (
                "Matched Qwen2.5-7B Instruct and Base checkpoints differ on description-order "
                "and negation/evidence topology."
            ),
            "status": (
                "supported_single_and_multitoken"
                if paired_checkpoint_difference
                else "not_supported"
            ),
            "evidence_grade": "moderate_within_one_matched_checkpoint_pair",
            "direct_support": ";".join(paired_targets),
            "counterevidence_or_limit": (
                "Observational checkpoint comparison; many training differences are bundled."
            ),
            "allowed_wording": "A replicated matched-checkpoint behavioral difference.",
            "forbidden_wording": "Causal effect of instruction tuning.",
        },
        {
            "claim_id": "C5_binary_accuracy_measurement_gap",
            "claim": (
                "Binary belief-versus-reality accuracy overstates typed source control."
            ),
            "status": "supported_all_tested_settings" if source_gap_all_settings else "partial",
            "evidence_grade": "moderate_high_across_tested_qwen_and_llama_answer_interfaces",
            "direct_support": (
                "Nine original checkpoint/scoring settings plus exact-balanced Qwen and "
                "Llama replications with positive world-bootstrap lower bounds."
            ),
            "counterevidence_or_limit": (
                "Forced-choice candidate interface and a limited Qwen/Llama checkpoint sample; prevalence is not naturalistic."
            ),
            "allowed_wording": (
                "Binary accuracy conceals typed wrong-source capture in all tested Qwen and Llama settings."
            ),
            "forbidden_wording": "Internal causal source-selection failure or human ToM deficit.",
        },
        {
            "claim_id": "C6_internal_mechanism",
            "claim": "The results identify an internal causal belief-binding mechanism.",
            "status": "not_supported",
            "evidence_grade": "behavioral_interface_only",
            "direct_support": "None.",
            "counterevidence_or_limit": (
                "All current outcomes are answer-interface log-probability contrasts."
            ),
            "allowed_wording": "Behavioral answer-interface arbitration or preference.",
            "forbidden_wording": "Internal causal source selection, circuit, or representation.",
        },
        {
            "claim_id": "C7_construction_task_invariance",
            "claim": (
                "The frozen construction pairs preserve event state, answer targets, and "
                "typed source identities."
            ),
            "status": (
                "supported_task_invariance_without_exact_description_length_subset"
                if strict_task_invariance and not exact_description_length_subset
                else "not_supported"
            ),
            "evidence_grade": "exact_manifest_audit_720_pairs",
            "direct_support": "strict_stimulus_audit_20260930",
            "counterevidence_or_limit": (
                "No pair is exactly matched in description-token length; lexical diagnostics "
                "do not establish manipulation purity."
            ),
            "allowed_wording": "Controlled construction contrasts under fixed task semantics.",
            "forbidden_wording": "Lexically matched isolated psycholinguistic primitive.",
        },
        {
            "claim_id": "C8_single_world_omission_stability",
            "claim": (
                "The non-null 40-world topology results survive deletion of any single world."
            ),
            "status": "supported_all_seven_non_null_cells" if single_world_omission_stability else "not_supported",
            "evidence_grade": "leave_one_world_out_world_bootstrap",
            "direct_support": "small_n_outlier_sensitivity_20260930",
            "counterevidence_or_limit": (
                "Single-world robustness does not establish population generality; the tested "
                "worlds remain synthetic and the checkpoint sample is limited."
            ),
            "allowed_wording": "No tested non-null result is driven by one crossed world.",
            "forbidden_wording": "Universal robustness or model-family generality.",
        },
        {
            "claim_id": "C9_lexical_prior_robustness",
            "claim": (
                "The binary-correct/typed-wrong gap remains positive after a global "
                "answer-token prior diagnostic."
            ),
            "status": (
                "supported_post_hoc_four_instruct_checkpoints"
                if lexical_source_gap_survives
                else "not_supported"
            ),
            "evidence_grade": "post_hoc_leave_one_world_out_additive_diagnostic",
            "direct_support": "lexical_prior_debias_20260930",
            "counterevidence_or_limit": (
                "Token effects are large and token-role assignment is imbalanced; the additive "
                "diagnostic is neither an orthogonal design nor a causal correction."
            ),
            "allowed_wording": (
                "The typed-source gap remains positive after the leave-one-world-out additive "
                "answer-token diagnostic in all four tested Instruct checkpoints."
            ),
            "forbidden_wording": (
                "All lexical confounds were eliminated or token debiasing causally isolates "
                "source control."
            ),
        },
        {
            "claim_id": "C10_exact_balanced_label_replication",
            "claim": (
                "The binary-correct/typed-wrong gap survives prospective exact answer-label "
                "balance in the named Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct checkpoints."
            ),
            "status": (
                "supported_two_named_cross_family_checkpoints"
                if balanced_label_two_checkpoint_replication
                else "not_supported"
            ),
            "evidence_grade": "prospective_exact_balance_40_world_two_checkpoint_replication",
            "direct_support": (
                "stage66_balanced_answer_labels;stage67_llama32_balanced_answer_labels;"
                "stage68_balanced_source_identifiability"
            ),
            "counterevidence_or_limit": (
                "The evidence covers two named checkpoints and eight single-token labels; it "
                "does not establish arbitrary-vocabulary or universal model-family transport."
            ),
            "allowed_wording": (
                "The measurement gap survives exact cyclic label balance in the two tested "
                "Qwen and Llama checkpoints."
            ),
            "forbidden_wording": (
                "All lexical confounds are eliminated, universal model-family generality, or "
                "internal causal source selection."
            ),
        },
        {
            "claim_id": "C11_query_aligned_measurement_gap",
            "claim": (
                "The binary-correct/typed-wrong gap persists when both the instruction and "
                "query target the queried belief."
            ),
            "status": (
                "supported_two_named_cross_family_checkpoints"
                if query_aligned_two_checkpoint_replication
                else "not_supported"
            ),
            "evidence_grade": "prespecified_query_aligned_40_world_two_checkpoint_control",
            "direct_support": "stage69_query_aligned_control_20261001",
            "counterevidence_or_limit": (
                "The result is behavioral and limited to two named checkpoints and a controlled "
                "forced-choice interface. Explicit source conflict reliably amplifies the gap "
                "for Qwen2.5-7B-Instruct but not for Llama-3.2-3B-Instruct."
            ),
            "allowed_wording": (
                "Binary evaluation misses typed wrong-source capture even when instruction and "
                "query both target the queried belief in the two tested checkpoints."
            ),
            "forbidden_wording": (
                "Internal causal source selection, arbitrary-vocabulary invariance, "
                "natural-language prevalence, or universal model-family generality."
            ),
        },
        {
            "claim_id": "C12_llama_complete_sequence_measurement_gap",
            "claim": (
                "The binary-correct/typed-wrong gap survives complete two-token sequence "
                "scoring in Llama-3.2-3B-Instruct."
            ),
            "status": (
                "supported_named_checkpoint_fixed_two_token_interface"
                if llama_multitoken_measurement_replication
                else "not_supported"
            ),
            "evidence_grade": "prespecified_20_world_complete_sequence_gate",
            "direct_support": "stage70_llama_multitoken_20261001",
            "counterevidence_or_limit": (
                "The eight candidate phrases are fixed and tokenizer-specific. All three "
                "full-sequence topology intervals include zero, so measurement robustness "
                "does not imply topology invariance."
            ),
            "allowed_wording": (
                "Typed wrong-source capture remains positive under the fixed equal-length "
                "two-token complete-sequence interface in the named Llama checkpoint."
            ),
            "forbidden_wording": (
                "Arbitrary-vocabulary invariance, topology invariance, model-family generality, "
                "or a matched Llama Base/Instruct effect."
            ),
        },
        {
            "claim_id": "C13_deepseek_complete_sequence_measurement_gap",
            "claim": (
                "The binary-correct/typed-wrong gap survives complete two-token sequence "
                "scoring in DeepSeek-R1-Distill-Qwen-7B."
            ),
            "status": (
                "supported_named_checkpoint_fixed_two_token_interface"
                if deepseek_multitoken_measurement_replication
                else "not_supported"
            ),
            "evidence_grade": "prespecified_20_world_named_checkpoint_complete_sequence_gate",
            "direct_support": "stage71_deepseek_multitoken_20261001",
            "counterevidence_or_limit": (
                "This is not an independent-architecture replication because the checkpoint "
                "uses a Qwen-family backbone and tokenizer. Description order retains the Qwen "
                "direction, but negation/evidential wording reverses it."
            ),
            "allowed_wording": (
                "Typed wrong-source capture remains positive under the fixed equal-length "
                "two-token complete-sequence interface in the named DeepSeek checkpoint."
            ),
            "forbidden_wording": (
                "Independent-family transport, joint topology invariance, arbitrary-vocabulary "
                "invariance, or a causal effect of distillation."
            ),
        },
        {
            "claim_id": "C14_qwen25_3b_complete_sequence_measurement_gap",
            "claim": (
                "The binary-correct/typed-wrong gap survives complete two-token sequence "
                "scoring in Qwen2.5-3B-Instruct."
            ),
            "status": (
                "supported_named_checkpoint_fixed_two_token_interface"
                if qwen3b_multitoken_measurement_replication
                else "not_supported"
            ),
            "evidence_grade": "prespecified_20_world_within_qwen_scale_complete_sequence_gate",
            "direct_support": "stage73_qwen25_3b_multitoken_20261001",
            "counterevidence_or_limit": (
                "This is a within-Qwen scale/checkpoint replication, not an independent-family "
                "test. Description order is positive, while reference and negation/evidence "
                "remain unresolved."
            ),
            "allowed_wording": (
                "Typed wrong-source capture remains positive under the fixed equal-length "
                "two-token complete-sequence interface in the named Qwen2.5-3B checkpoint."
            ),
            "forbidden_wording": (
                "Independent-family transport, complete topology invariance, arbitrary-vocabulary "
                "invariance, or a causal effect of scale."
            ),
        },
        {
            "claim_id": "C15_mistral_complete_sequence_measurement_gap",
            "claim": (
                "The binary-correct/typed-wrong gap survives complete two-token sequence "
                "scoring in Mistral-7B-Instruct-v0.3."
            ),
            "status": (
                "supported_named_independent_architecture_fixed_two_token_interface"
                if mistral_multitoken_measurement_replication
                else "not_supported"
            ),
            "evidence_grade": "prespecified_20_world_independent_architecture_complete_sequence_gate",
            "direct_support": "stage72_mistral_multitoken_20261001",
            "counterevidence_or_limit": (
                "The effect is small and covers one Mistral checkpoint with tokenizer-specific "
                "phrases. Description and reference are unresolved, while negation/evidence is "
                "negative, so the linguistic topology does not transport."
            ),
            "allowed_wording": (
                "Typed wrong-source capture remains positive under a fixed equal-length two-token "
                "interface in the named independent-architecture Mistral checkpoint."
            ),
            "forbidden_wording": (
                "Population-level model-family generality, topology invariance, arbitrary-"
                "vocabulary invariance, or a causal architecture effect."
            ),
        },
        {
            "claim_id": "C16_mistral_second_lexical_profile_replication",
            "claim": (
                "The Mistral complete-sequence measurement gap survives a second, "
                "wordpiece-disjoint two-token candidate vocabulary."
            ),
            "status": (
                "supported_two_frozen_vocabularies_with_magnitude_sensitivity"
                if mistral_second_lexical_profile_replication
                and mistral_gap_magnitude_vocabulary_sensitive
                else "supported_two_frozen_vocabularies"
                if mistral_second_lexical_profile_replication
                else "not_supported"
            ),
            "evidence_grade": "prespecified_paired_20_world_candidate_vocabulary_ablation",
            "direct_support": "stage74_mistral_lexical_profile_20261001",
            "counterevidence_or_limit": (
                "The second profile raises the hidden wrong-source rate by 7.78 percentage "
                "points [2.22, 14.58] and changes description-order topology from unresolved "
                "to positive. Two frozen vocabularies do not establish arbitrary-vocabulary "
                "invariance or profile equivalence."
            ),
            "allowed_wording": (
                "In the named Mistral checkpoint, typed wrong-source capture remains positive "
                "under two wordpiece-disjoint equal-length two-token vocabularies, while its "
                "magnitude and description-order topology are vocabulary-sensitive."
            ),
            "forbidden_wording": (
                "Arbitrary-vocabulary invariance, vocabulary equivalence, population-level "
                "generality, or an internal causal explanation."
            ),
        },
        {
            "claim_id": "C17_wrong_source_positive_margin",
            "claim": (
                "Typed wrong-source capture is not explained only by exact or near ties "
                "between queried belief and the winning wrong source."
            ),
            "status": (
                "supported_seven_named_profiles_at_frozen_1_5x_odds_margin"
                if all(float(row["ci_low"]) > 0 for row in wrong_source_margin_rows)
                else "not_supported"
            ),
            "evidence_grade": "frozen_threshold_20_world_bootstrap_margin_audit",
            "direct_support": "stage75_wrong_source_margin_20261001",
            "counterevidence_or_limit": (
                "Rates and retention vary substantially across profiles, from 1.67% to "
                "21.11% robust capture and from 47.8% to 86.9% retention. The audit does "
                "not pool checkpoints or identify an internal mechanism."
            ),
            "allowed_wording": (
                "At a fixed 1.5x odds margin, all seven named checkpoint/profile controls "
                "retain a positive world-bootstrap lower bound for typed wrong-source capture."
            ),
            "forbidden_wording": (
                "Population prevalence, pooled model-family generality, calibrated confidence, "
                "or an internal causal source-selection mechanism."
            ),
        },
    ]

    axis_path = OUT / "axis_evidence.csv"
    source_path = OUT / "source_identifiability_evidence.csv"
    claims_path = OUT / "claim_gate.csv"
    lexical_path = OUT / "lexical_prior_evidence.csv"
    balanced_path = OUT / "balanced_label_evidence.csv"
    query_aligned_path = OUT / "query_aligned_evidence.csv"
    llama_multitoken_path = OUT / "llama_multitoken_evidence.csv"
    deepseek_multitoken_path = OUT / "deepseek_multitoken_evidence.csv"
    qwen3b_multitoken_path = OUT / "qwen25_3b_multitoken_evidence.csv"
    mistral_multitoken_path = OUT / "mistral_multitoken_evidence.csv"
    mistral_lexical_b_path = OUT / "mistral_lexical_b_multitoken_evidence.csv"
    mistral_lexical_comparison_path = OUT / "mistral_lexical_profile_comparison.csv"
    wrong_source_margin_path = OUT / "wrong_source_margin_evidence.csv"
    write_csv(axis_path, axis_rows)
    write_csv(source_path, source_rows)
    write_csv(lexical_path, lexical_rows)
    write_csv(balanced_path, balanced_rows)
    write_csv(query_aligned_path, query_aligned_rows)
    write_csv(llama_multitoken_path, llama_multitoken_rows)
    write_csv(deepseek_multitoken_path, deepseek_multitoken_rows)
    write_csv(qwen3b_multitoken_path, qwen3b_multitoken_rows)
    write_csv(mistral_multitoken_path, mistral_multitoken_rows)
    write_csv(mistral_lexical_b_path, mistral_lexical_b_rows)
    write_csv(mistral_lexical_comparison_path, [mistral_lexical_comparison])
    write_csv(wrong_source_margin_path, wrong_source_margin_rows)
    write_csv(claims_path, claim_rows)

    gates = {
        "description_order_qwen_lineage_transport": description_qwen_transport,
        "description_order_cross_family_transport": description_cross_family_transport,
        "negation_evidence_transport": negation_transport,
        "reference_form_universal_null": reference_universal_null,
        "matched_checkpoint_difference_single_and_multitoken": paired_checkpoint_difference,
        "binary_accuracy_gap_all_nine_settings": source_gap_all_settings,
        "strict_task_invariance_all_720_pairs": strict_task_invariance,
        "exact_description_token_length_subset_available": exact_description_length_subset,
        "single_world_omission_stability_all_non_null_cells": single_world_omission_stability,
        "typed_source_gap_survives_loo_lexical_prior_debias": lexical_source_gap_survives,
        "typed_source_gap_survives_exact_label_balance_two_checkpoints": balanced_label_two_checkpoint_replication,
        "typed_source_gap_survives_query_alignment_two_checkpoints": query_aligned_two_checkpoint_replication,
        "source_conflict_amplification_models": list(conflict_amplification_models),
        "typed_source_gap_survives_llama_complete_two_token_sequence": llama_multitoken_measurement_replication,
        "typed_source_gap_survives_deepseek_complete_two_token_sequence": deepseek_multitoken_measurement_replication,
        "typed_source_gap_survives_qwen25_3b_complete_two_token_sequence": qwen3b_multitoken_measurement_replication,
        "typed_source_gap_survives_mistral_complete_two_token_sequence": mistral_multitoken_measurement_replication,
        "complete_sequence_measurement_gap_has_independent_architecture_replication": mistral_multitoken_measurement_replication,
        "typed_source_gap_survives_second_mistral_two_token_vocabulary": mistral_second_lexical_profile_replication,
        "mistral_hidden_gap_magnitude_vocabulary_sensitive": mistral_gap_magnitude_vocabulary_sensitive,
        "typed_wrong_source_survives_frozen_1_5x_odds_margin_all_seven_profiles": all(
            float(row["ci_low"]) > 0 for row in wrong_source_margin_rows
        ),
        "arbitrary_vocabulary_invariance": False,
        "model_family_generality": False,
        "internal_causal_mechanism": False,
    }
    complete = (
        decisions_complete
        and len(axis_rows) == 27
        and len(source_rows) == 9
        and len(lexical_rows) == 4
        and lexical_source_gap_survives
        and len(balanced_rows) == 2
        and query_aligned_two_checkpoint_replication
        and llama_multitoken_measurement_replication
        and deepseek_multitoken_measurement_replication
        and qwen3b_multitoken_measurement_replication
        and mistral_multitoken_measurement_replication
        and mistral_second_lexical_profile_replication
        and all(float(row["ci_low"]) > 0 for row in wrong_source_margin_rows)
    )
    decision = {
        "decision": (
            "coling_bounded_claim_spine_validated"
            if complete
            and description_qwen_transport
            and paired_checkpoint_difference
            and source_gap_all_settings
            else "coling_claim_spine_incomplete"
        ),
        "complete": complete,
        "n_axis_evidence_rows": len(axis_rows),
        "n_source_evidence_rows": len(source_rows),
        "n_lexical_prior_evidence_rows": len(lexical_rows),
        "n_balanced_label_evidence_rows": len(balanced_rows),
        "n_query_aligned_evidence_rows": len(query_aligned_rows),
        "n_llama_multitoken_evidence_rows": len(llama_multitoken_rows),
        "n_deepseek_multitoken_evidence_rows": len(deepseek_multitoken_rows),
        "n_qwen25_3b_multitoken_evidence_rows": len(qwen3b_multitoken_rows),
        "n_mistral_multitoken_evidence_rows": len(mistral_multitoken_rows),
        "n_mistral_lexical_b_multitoken_evidence_rows": len(mistral_lexical_b_rows),
        "n_mistral_lexical_profile_comparison_rows": 1,
        "n_wrong_source_margin_evidence_rows": len(wrong_source_margin_rows),
        "n_claims": len(claim_rows),
        "gates": gates,
        "central_claim": (
            "Language form changes behavioral typed source arbitration, but robustness is "
            "axis-, checkpoint/family-, and candidate-vocabulary-specific: description order transports across the "
            "tested Qwen Instruct checkpoints but not to Llama-3.2-3B-Instruct; "
            "negation/evidence and reference form are also checkpoint-bound."
        ),
        "measurement_claim": (
            "Binary belief-versus-reality accuracy conceals typed wrong-source capture in all "
            "nine original checkpoint/scoring settings across Qwen and Llama, and the gap "
            "survives prospective exact answer-label balance in the named Qwen2.5-7B-Instruct "
            "and Llama-3.2-3B-Instruct checkpoints. The gap also persists when both the "
            "instruction and query target the queried belief: 7.14% [6.26%, 8.05%] for Qwen "
            "and 25.94% [23.87%, 28.00%] for Llama. Explicit source conflict adds a small "
            "reliable amplification for Qwen, but not for Llama. Under complete two-token "
            "sequence scoring, the hidden wrong-source rate is 12.36% [7.64%, 17.22%] for "
            "Qwen2.5-7B-Instruct, 24.31% [15.14%, 33.61%] for Llama-3.2-3B-Instruct, "
            "and 13.06% [7.92%, 20.14%] for DeepSeek-R1-Distill-Qwen-7B. The DeepSeek "
            "checkpoint uses a Qwen-family backbone and is not an independent-architecture test. "
            "The gap is also 17.08% [7.22%, 29.31%] for Qwen2.5-3B-Instruct and 2.78% "
            "[0.83%, 5.42%] for Mistral-7B-Instruct-v0.3. Mistral supplies an independent-"
            "architecture replication of the measurement gap, while its description/reference "
            "intervals are unresolved and its negation/evidence effect is negative. Under a "
            "second wordpiece-disjoint Mistral vocabulary, the gap is 10.56% [5.00%, 17.22%], "
            "with a paired increase of 7.78 points [2.22, 14.58]. Thus the measurement failure "
            "replicates across both frozen vocabularies, but its magnitude is vocabulary-sensitive. "
            "At a frozen 1.5x odds margin, all seven tested checkpoint/profile controls retain "
            "positive world-bootstrap lower bounds, ruling out exact or near ties as a complete "
            "explanation of the behavioral measurement gap."
        ),
        "allowed_scope": "tested named Qwen, Llama, DeepSeek, and Mistral checkpoints, two frozen Mistral candidate vocabularies, frozen stimuli, behavioral answer interface",
        "forbidden_scope": (
            "model-family generality, human psycholinguistic universality, natural-language "
            "prevalence, causal instruction-tuning attribution, or internal causal mechanism"
        ),
        "input_sha256": input_hashes,
        "output_sha256": {
            axis_path.name: sha256(axis_path),
            source_path.name: sha256(source_path),
            lexical_path.name: sha256(lexical_path),
            balanced_path.name: sha256(balanced_path),
            query_aligned_path.name: sha256(query_aligned_path),
            llama_multitoken_path.name: sha256(llama_multitoken_path),
            deepseek_multitoken_path.name: sha256(deepseek_multitoken_path),
            qwen3b_multitoken_path.name: sha256(qwen3b_multitoken_path),
            mistral_multitoken_path.name: sha256(mistral_multitoken_path),
            mistral_lexical_b_path.name: sha256(mistral_lexical_b_path),
            mistral_lexical_comparison_path.name: sha256(mistral_lexical_comparison_path),
            wrong_source_margin_path.name: sha256(wrong_source_margin_path),
            claims_path.name: sha256(claims_path),
        },
    }
    decision_path = OUT / "claim_evidence_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# COLING bounded claim/evidence synthesis",
        "",
        "Date: 2026-10-01",
        "",
        f"Decision: `{decision['decision']}`",
        "",
        "## Research spine",
        "",
        str(decision["central_claim"]),
        "",
        str(decision["measurement_claim"]),
        "",
        "## Claim gates",
        "",
        "| Claim | Status | Evidence grade | Critical boundary |",
        "|---|---|---|---|",
    ]
    for row in claim_rows:
        lines.append(
            f"| {row['claim']} | `{row['status']}` | {row['evidence_grade']} | "
            f"{row['counterevidence_or_limit']} |"
        )
    lines.extend(
        [
            "",
            "## Reader-facing hierarchy",
            "",
            "1. Lead with the measurement problem: binary accuracy can label a response "
            "correct even when another typed source outranks the queried belief.",
            "2. Lead the robustness case with the prospective exact label-balance result in "
            "the named Qwen and Llama checkpoints; keep this distinct from topology transport.",
            "3. Use the query-aligned control to show that the measurement gap is not contingent "
            "on an explicit instruction/query source conflict; report conflict amplification "
            "as Qwen-specific rather than shared.",
            "4. Use the Qwen, Llama, and Mistral complete-sequence results to establish "
            "robustness to a fixed equal-length two-token answer interface, with DeepSeek as an "
            "additional named Qwen-backbone checkpoint. The second wordpiece-disjoint Mistral "
            "profile shows that the gap survives two frozen vocabularies while its magnitude "
            "changes. Do not convert this into arbitrary-vocabulary, population-level model-"
            "family, or topology invariance.",
            "5. Present description order as a Qwen-lineage transport result with a direct "
            "Llama boundary, not as a cross-family linguistic law.",
            "6. Use negation/evidence and reference form as informative boundaries, not as "
            "failed clutter: they show that language sensitivity is axis- and checkpoint-specific.",
            "7. Present the matched Instruct/Base separation as a behavioral checkpoint "
            "difference, never as a causal instruction-tuning effect.",
            "8. Describe the stimuli as controlled construction packages: all 720 pairs "
            "preserve task semantics, but no exact description-token-length subset exists.",
            "9. Report that all seven non-null 40-world cells survive every single-world "
            "omission; keep this separate from model-family generality.",
            "10. Treat leave-one-world-out lexical debiasing as a post-hoc robustness "
            "diagnostic: all four adjusted gaps remain positive, but token effects are "
            "large and token-role assignment is not balanced.",
            "",
            "## Scope boundary",
            "",
            f"Allowed: {decision['allowed_scope']}.",
            "",
            f"Forbidden: {decision['forbidden_scope']}.",
            "",
            "This is an internal research synthesis. No manuscript source was modified.",
        ]
    )
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

