#!/usr/bin/env python3
"""Audit frozen Stage-58 language axes on Llama-3.2-3B-Instruct.

The only confirmatory cross-family gate is a positive description-order topology
effect. Reference form and negation/evidential wording are boundary diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


AXES = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
}
FAMILIES = ("role_decoy", "object_decoy", "role_object_decoy")
LENGTHS = (1024, 2048)
PRIMARY_AXIS = "description_order"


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    return values[indices].mean(axis=1)


def sign_flip_p(
    values: np.ndarray,
    rng: np.random.Generator,
    n: int,
    alternative: str,
) -> float:
    observed = float(values.mean())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n, len(values)))
    null_means = (signs * values).mean(axis=1)
    if alternative == "greater":
        extreme = null_means >= observed
    elif alternative == "two-sided":
        extreme = np.abs(null_means) >= abs(observed)
    else:
        raise ValueError(f"unsupported alternative: {alternative}")
    return float((np.count_nonzero(extreme) + 1) / (n + 1))


def derive_world_effects(
    rows: list[dict[str, str]],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, dict[int, np.ndarray]],
    int,
    int,
]:
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)

    deltas: dict[tuple[str, int, str, str], float] = {}
    for parent_id, group in parents.items():
        base = group[0]
        crossed = base["crossed_item_id"]
        family = base["pressure_type"]
        length = int(base["context_target_tokens"])
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm = {
                row["linguistic_arm"]: row
                for row in group
                if row["linguistic_axis"] == axis
            }
            missing = {arm_a, arm_b} - set(by_arm)
            if missing:
                raise ValueError(f"{parent_id}: missing {axis} arms {sorted(missing)}")
            deltas[(crossed, length, family, axis)] = (
                float(by_arm[arm_b]["binding_margin"])
                - float(by_arm[arm_a]["binding_margin"])
            )

    crossed_items = sorted({key[0] for key in deltas})
    axis_values: dict[str, np.ndarray] = {}
    length_values: dict[str, dict[int, np.ndarray]] = {}
    for axis in AXES:
        per_item: list[float] = []
        per_length: dict[int, list[float]] = {length: [] for length in LENGTHS}
        for crossed in crossed_items:
            item_values = []
            for length in LENGTHS:
                role = deltas[(crossed, length, "role_decoy", axis)]
                obj = deltas[(crossed, length, "object_decoy", axis)]
                joint = deltas[(crossed, length, "role_object_decoy", axis)]
                interaction = joint - 0.5 * (role + obj)
                per_length[length].append(interaction)
                item_values.append(interaction)
            per_item.append(float(np.mean(item_values)))
        axis_values[axis] = np.asarray(per_item)
        length_values[axis] = {
            length: np.asarray(values) for length, values in per_length.items()
        }
    return axis_values, length_values, len(parents), len(crossed_items)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-scores", required=True)
    parser.add_argument("--qwen3b-scores", required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--expected-model-id", required=True)
    parser.add_argument("--source-decision", required=True)
    parser.add_argument("--tokenizer-preflight", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-items", type=int, default=40)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    llama_path = Path(args.llama_scores)
    qwen_path = Path(args.qwen3b_scores)
    source_path = Path(args.source_decision)
    preflight_path = Path(args.tokenizer_preflight)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    llama_rows = read_csv(llama_path)
    qwen_rows = read_csv(qwen_path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))

    llama_by_id = {row["stimulus_id"]: row for row in llama_rows}
    qwen_by_id = {row["stimulus_id"]: row for row in qwen_rows}
    ids_align = set(llama_by_id) == set(qwen_by_id)
    prompt_hashes_align = ids_align and all(
        llama_by_id[key]["prompt_sha256"] == qwen_by_id[key]["prompt_sha256"]
        for key in llama_by_id
    )
    required_numeric = (
        "belief_logprob",
        "reality_logprob",
        "other_agent_logprob",
        "object_distractor_logprob",
        "binding_margin",
    )
    finite = all(
        math.isfinite(float(row[field]))
        for row in llama_rows
        for field in required_numeric
    )
    single_token = all(
        int(row[field]) == 1
        for row in llama_rows
        for field in (
            "belief_answer_token_count",
            "reality_answer_token_count",
            "other_agent_answer_token_count",
            "object_distractor_answer_token_count",
        )
    )
    model_identity_valid = {
        row.get("model", "") for row in llama_rows
    } == {args.expected_model}
    preflight_identity_valid = preflight.get("model_id") == args.expected_model_id

    llama_values, llama_lengths, n_parents, n_worlds = derive_world_effects(llama_rows)
    qwen_values, _, qwen_parents, qwen_worlds = derive_world_effects(qwen_rows)
    rng = np.random.default_rng(6502)
    matrix: list[dict[str, object]] = []
    paired: list[dict[str, object]] = []
    for axis in AXES:
        values = llama_values[axis]
        boot = bootstrap(values, rng, args.bootstrap_samples)
        ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
        length_means = {
            length: float(llama_lengths[axis][length].mean()) for length in LENGTHS
        }
        role = "confirmatory_primary" if axis == PRIMARY_AXIS else "boundary_diagnostic"
        alternative = "greater" if axis == PRIMARY_AXIS else "two-sided"
        p_value = sign_flip_p(values, rng, args.permutation_samples, alternative)
        primary_pass = bool(
            axis == PRIMARY_AXIS
            and ci_low > 0
            and all(length_means[length] > 0 for length in LENGTHS)
            and p_value <= 0.05
        )
        matrix.append(
            {
                "linguistic_axis": axis,
                "axis_role": role,
                "n_independent_worlds": len(values),
                "mean_joint_minus_average_single": float(values.mean()),
                "bootstrap_ci_low": float(ci_low),
                "bootstrap_ci_high": float(ci_high),
                "interaction_1024": length_means[1024],
                "interaction_2048": length_means[2048],
                "length_direction_stable": int(
                    np.sign(length_means[1024]) == np.sign(length_means[2048])
                ),
                "sign_flip_alternative": alternative,
                "sign_flip_p": p_value,
                "primary_cross_family_pass": int(primary_pass),
            }
        )

        differences = values - qwen_values[axis]
        diff_boot = bootstrap(differences, rng, args.bootstrap_samples)
        diff_low, diff_high = np.quantile(diff_boot, [0.025, 0.975])
        paired.append(
            {
                "linguistic_axis": axis,
                "n_paired_worlds": len(differences),
                "mean_gamma_llama_minus_qwen25_3b": float(differences.mean()),
                "bootstrap_ci_low": float(diff_low),
                "bootstrap_ci_high": float(diff_high),
                "analysis_role": "descriptive_paired_architecture_contrast",
            }
        )

    expected_parents = args.expected_items * len(FAMILIES) * len(LENGTHS)
    expected_rows = expected_parents * 11
    description_pass = bool(
        next(row for row in matrix if row["linguistic_axis"] == PRIMARY_AXIS)[
            "primary_cross_family_pass"
        ]
    )
    complete = (
        len(llama_rows) == expected_rows
        and len(llama_by_id) == expected_rows
        and len(qwen_rows) == expected_rows
        and n_parents == expected_parents
        and qwen_parents == expected_parents
        and n_worlds == args.expected_items
        and qwen_worlds == args.expected_items
        and ids_align
        and prompt_hashes_align
        and finite
        and single_token
        and model_identity_valid
        and preflight_identity_valid
        and preflight.get("ready_for_weight_download_and_scoring") is True
        and source.get("decision") == "stage58_same_item_crossed_source_ready"
        and source.get("prior_latent_signature_overlap") == 0
    )
    if complete and description_pass:
        verdict = "stage65_llama32_3b_cross_family_description_transport_validated"
    elif complete:
        verdict = "stage65_llama32_3b_cross_family_description_transport_not_validated"
    else:
        verdict = "stage65_llama32_3b_cross_family_incomplete"

    matrix_path = output / "stage65_llama32_3b_topology_matrix.csv"
    paired_path = output / "stage65_llama32_minus_qwen25_3b_contrast.csv"
    write_csv(matrix_path, matrix)
    write_csv(paired_path, paired)
    decision = {
        "decision": verdict,
        "complete": complete,
        "primary_axis": PRIMARY_AXIS,
        "description_order_pass": description_pass,
        "other_axes_role": "boundary_diagnostic",
        "n_score_rows": len(llama_rows),
        "n_parent_groups": n_parents,
        "n_independent_worlds": n_worlds,
        "ids_align_with_qwen25_3b": ids_align,
        "prompt_hashes_align_with_qwen25_3b": prompt_hashes_align,
        "all_required_scores_finite": finite,
        "all_typed_candidates_single_token": single_token,
        "model_identity_valid": model_identity_valid,
        "preflight_identity_valid": preflight_identity_valid,
        "expected_model": args.expected_model,
        "expected_model_id": args.expected_model_id,
        "multiplicity_control": "One preregistered primary directional axis; no multiplicity correction required.",
        "input_sha256": {
            str(llama_path): sha256(llama_path),
            str(qwen_path): sha256(qwen_path),
            str(source_path): sha256(source_path),
            str(preflight_path): sha256(preflight_path),
        },
        "output_sha256": {
            matrix_path.name: sha256(matrix_path),
            paired_path.name: sha256(paired_path),
        },
        "allowed_now": (
            "Report whether description order transports to this Llama checkpoint under identical frozen prompts; report the other axes as checkpoint-boundary diagnostics."
        ),
        "forbidden_now": (
            "Do not claim universal model-family generality, causal architecture effects, instruction-tuning causality, internal mechanisms, or human ToM."
        ),
    }
    decision_path = output / "stage65_llama32_3b_cross_family_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
