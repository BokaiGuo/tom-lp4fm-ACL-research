#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707")
PROTO_DIR = BASE_DIR / "stage14_flip_budget_intervention_protocol"
ALL_MODEL_DIR = BASE_DIR / "all_model_all_experiments_20260718"
OUT_DIR = BASE_DIR / "negative_result_positive_contribution_20260719"


NEGATIVE_OBJECTS: list[dict[str, Any]] = [
    {
        "block": "readability_control_dissociation",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "query_probe_positive_patch_negative",
        "path": BASE_DIR / "stage4_probe_site_dissociation/stage4_paper_decision.json",
        "negative_if": ["patch_negative", "dissociation"],
        "attack_closed": "linear-probe readability equals causal answer control",
        "positive_interpretation": "readable belief is a representational observable, not an identified answer controller",
        "paper_claim": "probe-positive / intervention-negative dissociation under typed pressure",
        "forbidden_claim": "query-local belief direction is the causal controller",
    },
    {
        "block": "single_direction_boundary",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "final_token_random_ensemble",
        "path": BASE_DIR
        / "stage5_final_token_random_ensemble_alpha_sweep/stage5_random_ensemble_decision.json",
        "negative_if": ["not_selective", "negative"],
        "attack_closed": "single final-token belief direction is selective causal control",
        "positive_interpretation": "margin movement is not answer control unless it crosses typed flip budgets under random calibration",
        "paper_claim": "negative calibration motivates answer-interface flip-budget primitive",
        "forbidden_claim": "final-token steering proves selective causal belief control",
    },
    {
        "block": "policy_mediation_boundary",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "residualized_no_final_multisite",
        "path": PROTO_DIR / "stage15_residualized_multisite_decision.json",
        "negative_if": ["not_promoted", "negative"],
        "attack_closed": "non-final policy/query sites mediate answer control after final shortcut removal",
        "positive_interpretation": "raw multi-site effects are explained by direct final-readout access under matched controls",
        "paper_claim": "bounded final-readout shortcut boundary",
        "forbidden_claim": "policy-channel mediation has been demonstrated",
    },
    {
        "block": "writer_localization_boundary",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "component_writer",
        "path": PROTO_DIR / "stage17_component_writer_decision.json",
        "negative_if": ["not_localized", "negative"],
        "attack_closed": "single self-attn or MLP branch writes the answer-interface effect",
        "positive_interpretation": "the answer-interface effect is not localized by the tested single component intervention",
        "paper_claim": "writer localization remains bounded; named geometry is interface-level",
        "forbidden_claim": "complete internal writer localization",
    },
    {
        "block": "writer_localization_boundary",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "distributed_writer_bundle",
        "path": PROTO_DIR / "stage18_distributed_writer_decision.json",
        "negative_if": ["not_found", "negative"],
        "attack_closed": "tested branch/layer bundles fully explain the final-readout shortcut",
        "positive_interpretation": "the tested bundles do not recover a stable internal writer; the supported object stays at answer-interface geometry",
        "paper_claim": "distributed-writer search is negative under current gates",
        "forbidden_claim": "complete distributed writer mechanism",
    },
    {
        "block": "scale_boundary",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "experiment": "fixed_layer_transfer",
        "path": PROTO_DIR / "stage22_model_family_replication_decision.json",
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "named 7B rows are fixed-layer portable to 1.5B",
        "positive_interpretation": "the 7B geometry is not a trivial anatomical vector copied across scale",
        "paper_claim": "fixed-layer portability is blocked at tested 1.5B",
        "forbidden_claim": "all small models lack related geometry",
    },
    {
        "block": "scale_boundary",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "experiment": "functional_layer_transfer",
        "path": PROTO_DIR / "stage25_functional_answer_simplex_model_family_decision.json",
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "1.5B failure is only wrong anatomical layer choice",
        "positive_interpretation": "split-half functional layer search still does not recover the named answer-simplex controller",
        "paper_claim": "functional-layer rescue is blocked at tested 1.5B",
        "forbidden_claim": "functional search authorizes model-family transfer",
    },
    {
        "block": "scale_boundary",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "experiment": "intermediate_functional_transfer",
        "path": PROTO_DIR / "stage27_scale_threshold_answer_simplex_decision.json",
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "there is no intermediate point between small negative and 7B positive",
        "positive_interpretation": "tested intermediate scale remains below the answer-interface transfer threshold under repaired gates",
        "paper_claim": "3B is a controlled intermediate negative boundary",
        "forbidden_claim": "every intermediate model lacks related geometry",
    },
    {
        "block": "eligibility_boundary",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "experiment": "eligible_only_rescue",
        "path": PROTO_DIR / "stage26_eligible_functional_answer_simplex_decision.json",
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "negative transfer is caused only by already-correct or no-budget rows",
        "positive_interpretation": "the small-scale boundary survives behavioral eligibility repair",
        "paper_claim": "1.5B negative is not an eligibility artifact",
        "forbidden_claim": "eligibility filtering proves transfer",
    },
    {
        "block": "eligibility_boundary",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "experiment": "intermediate_eligible_rescue",
        "path": PROTO_DIR / "stage28_eligible_scale_threshold_decision.json",
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "3B negative is caused only by behavioral ineligibility",
        "positive_interpretation": "the intermediate-scale boundary survives eligible-only repair",
        "paper_claim": "3B negative is not an eligibility artifact",
        "forbidden_claim": "eligible-only filtering authorizes broad transfer",
    },
    {
        "block": "compression_boundary",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "shared_rank3_basis",
        "path": PROTO_DIR / "stage32_shared_answer_interface_basis_decision.json",
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "one shared rank-3 basis explains all named rows",
        "positive_interpretation": "named 7B rows are row-local or condition-local under the tested compression",
        "paper_claim": "the 7B geometry is not explained by the tested shared low-rank basis",
        "forbidden_claim": "no shared subspace can exist at any rank or training objective",
    },
    {
        "block": "anchor_boundary",
        "model": "DeepSeek-R1-Distill-Qwen-7B",
        "experiment": "clean_second_text_anchor",
        "path": Path(
            "runs/stage33_high_capacity_anchor_deepseek_hf_mirror_curl_20260713_115406/"
            "audit/stage33_high_capacity_anchor_decision.json"
        ),
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "the 7B positive is automatically shared by another text-only high-capacity Qwen-derived checkpoint",
        "positive_interpretation": "post-training or checkpoint interface matters; high capacity alone is insufficient",
        "paper_claim": "clean second text-only anchor is a negative boundary",
        "forbidden_claim": "all text-only 7B checkpoints fail",
    },
    {
        "block": "anchor_boundary",
        "model": "Qwen/Qwen3-8B",
        "experiment": "qwen3_8b_anchor",
        "path": Path(
            "runs/stage33_high_capacity_anchor_qwen3_8b_offload_after_qwen25_20260713/"
            "audit/stage33_high_capacity_anchor_decision.json"
        ),
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "a larger Qwen-family text model recovers the same answer-interface rows",
        "positive_interpretation": "the tested Qwen3 interface shows strong but nonspecific answer-channel movement; target does not beat controls",
        "paper_claim": "Qwen3-8B is a high-capacity specificity/leak boundary",
        "forbidden_claim": "all Qwen-family high-capacity checkpoints fail",
    },
    {
        "block": "anchor_boundary",
        "model": "Qwen/Qwen2.5-7B",
        "experiment": "qwen25_7b_base_anchor",
        "path": Path(
            "runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713/"
            "audit/stage33_high_capacity_anchor_decision.json"
        ),
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "the effect is merely Qwen2.5-7B base architecture",
        "positive_interpretation": "instruction tuning or answer-interface alignment, not just base architecture, is implicated",
        "paper_claim": "Qwen2.5-7B base is a target-specificity boundary",
        "forbidden_claim": "base model cannot contain any related latent geometry",
    },
    {
        "block": "decoder_family_boundary",
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "experiment": "vl_text_decoder_anchor",
        "path": PROTO_DIR / "stage33b_vl_text_decoder_anchor/stage33_high_capacity_anchor_decision.json",
        "negative_if": ["not_replicated", "negative"],
        "attack_closed": "the same named rows are decoder-family universal",
        "positive_interpretation": "VL decoder fallback changes the answer-interface boundary even when text-only evaluation is used",
        "paper_claim": "VL text-decoder fallback is a decoder-family boundary",
        "forbidden_claim": "all text-only 7B anchors fail",
    },
]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _as_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any, digits: int = 3) -> str:
    parsed = _as_float(value)
    if parsed is None:
        return "" if value in ("", None) else str(value)
    return f"{parsed:.{digits}f}"


def _decision(data: dict[str, Any]) -> str:
    return str(data.get("decision") or data.get("verdict") or data.get("readiness") or "")


def _first_value(data: dict[str, Any], keys: list[str], default: Any = "") -> Any:
    for key in keys:
        value = data.get(key)
        if value not in ("", None):
            return value
    return default


def _best_row(data: dict[str, Any]) -> dict[str, Any]:
    for key in [
        "best_functional_answer_simplex_row",
        "best_high_capacity_anchor_row",
        "best_shared_answer_interface_basis_row",
        "best_readout_subspace_row",
        "best_residualized_multisite_row",
        "best_component_writer_row",
        "best_distributed_writer_row",
    ]:
        value = data.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _counts(data: dict[str, Any]) -> tuple[str, str]:
    passed = _first_value(
        data,
        [
            "n_answer_simplex_subspace_gate_passed_rows",
            "n_functional_model_family_gate_passed_rows",
            "n_high_capacity_anchor_gate_passed_rows",
            "n_shared_answer_interface_basis_gate_passed_rows",
            "n_model_family_replication_gate_passed_rows",
            "n_eligible_functional_gate_passed_rows",
            "n_residualized_multisite_gate_passed_rows",
            "n_component_writer_gate_passed_rows",
            "n_distributed_writer_gate_passed_rows",
            "n_gate_passed_rows",
        ],
        "",
    )
    total = _first_value(
        data,
        [
            "n_source_rows",
            "n_complete_source_rows",
            "n_complete_rows",
            "n_cell_layer_rows",
            "n_gate_rows",
            "n_component_rows",
            "n_bundle_rows",
            "n_rows",
        ],
        "",
    )
    return str(passed), str(total)


def _gate_signatures(data: dict[str, Any]) -> list[str]:
    best = _best_row(data)
    signatures: list[str] = []
    decision = _decision(data)
    passed = _first_value(
        data,
        [
            "n_answer_simplex_subspace_gate_passed_rows",
            "n_functional_model_family_gate_passed_rows",
            "n_high_capacity_anchor_gate_passed_rows",
            "n_shared_answer_interface_basis_gate_passed_rows",
            "n_model_family_replication_gate_passed_rows",
            "n_eligible_functional_gate_passed_rows",
            "n_gate_passed_rows",
        ],
        "",
    )
    total = _first_value(
        data,
        [
            "n_source_rows",
            "n_complete_source_rows",
            "n_complete_rows",
            "n_cell_layer_rows",
            "n_gate_rows",
        ],
        "",
    )
    if (
        passed not in ("", "0", 0, None)
        and total not in ("", "0", 0, None)
        and str(passed) == str(total)
    ):
        if "functional" in decision:
            return ["gate_passed_functional_stability"]
        if "high_capacity_anchor" in decision:
            return ["gate_passed_anchor_rerun"]
        return ["gate_passed"]

    coverage = _first_value(best, ["coverage_gate_passed", "evaluation_coverage_gate_passed"], None)
    if coverage in (0, "0", False):
        signatures.append("coverage_failed")

    target_budget = _as_float(
        _first_value(
            best,
            [
                "target_simplex_budget_effect",
                "evaluation_target_simplex_budget_effect",
                "target_budget_effect",
                "mean_signed_budget_effect",
            ],
            None,
        )
    )
    max_control_budget = _as_float(
        _first_value(
            best,
            [
                "max_control_budget_effect",
                "evaluation_max_control_budget_effect",
            ],
            None,
        )
    )
    budget_gap = _as_float(
        _first_value(
            best,
            [
                "target_minus_max_control_budget",
                "evaluation_target_minus_max_control_budget",
            ],
            None,
        )
    )
    target_argmax = _as_float(
        _first_value(
            best,
            [
                "target_simplex_argmax_success_rate",
                "evaluation_target_simplex_argmax_success_rate",
                "target_argmax_success_rate",
            ],
            None,
        )
    )
    max_control_argmax = _as_float(
        _first_value(
            best,
            [
                "max_control_argmax_success_rate",
                "evaluation_max_control_argmax_success_rate",
            ],
            None,
        )
    )
    argmax_gap = _as_float(
        _first_value(
            best,
            [
                "target_minus_max_control_argmax",
                "evaluation_target_minus_max_control_argmax",
            ],
            None,
        )
    )
    leak = _as_float(
        _first_value(
            best,
            [
                "target_simplex_leak_rate",
                "evaluation_target_simplex_leak_rate",
                "target_leak_rate",
            ],
            None,
        )
    )

    if target_budget is not None and target_budget < 0.5:
        signatures.append("target_budget_weak")
    if budget_gap is not None and budget_gap < 0.35:
        signatures.append("specificity_budget_failed")
    if (
        target_budget is not None
        and max_control_budget is not None
        and target_budget <= max_control_budget
    ):
        signatures.append("control_budget_ge_target")
    if target_argmax is not None and target_argmax < 0.2:
        signatures.append("argmax_failed")
    if argmax_gap is not None and argmax_gap < 0.05:
        signatures.append("specificity_argmax_failed")
    if (
        target_argmax is not None
        and max_control_argmax is not None
        and target_argmax <= max_control_argmax
    ):
        signatures.append("control_argmax_ge_target")
    if leak is not None and leak > 0.3:
        signatures.append("leak_failed")

    if not signatures:
        if "not_localized" in decision:
            signatures.append("localization_failed")
        elif "not_found" in decision:
            signatures.append("path_not_found")
        elif "not_replicated" in decision:
            signatures.append("replication_gate_failed")
        elif "not_promoted" in decision:
            signatures.append("promotion_gate_failed")
        elif "incomplete" in decision:
            signatures.append("incomplete_coverage")
        elif not decision:
            signatures.append("missing_decision")
        else:
            signatures.append("non_promoted_boundary")
    return signatures


def _diagnosis_from_signatures(signatures: list[str]) -> str:
    sig = set(signatures)
    if "gate_passed_functional_stability" in sig:
        return "positive same-checkpoint functional stability"
    if "gate_passed_anchor_rerun" in sig:
        return "positive same-checkpoint anchor rerun"
    if "gate_passed" in sig:
        return "positive gate-passed boundary anchor"
    if "leak_failed" in sig and (
        "control_budget_ge_target" in sig or "control_argmax_ge_target" in sig
    ):
        return "effect exists but is not channel-specific"
    if "leak_failed" in sig:
        return "intervention changes off-policy channels too strongly"
    if "control_budget_ge_target" in sig or "control_argmax_ge_target" in sig:
        return "matched controls explain the apparent target effect"
    if "target_budget_weak" in sig or "argmax_failed" in sig:
        return "target channel does not reliably cross the answer boundary"
    if "coverage_failed" in sig or "incomplete_coverage" in sig:
        return "not enough completed rows for scientific promotion"
    if "localization_failed" in sig or "path_not_found" in sig:
        return "tested internal localization object is too narrow"
    if "replication_gate_failed" in sig:
        return "transfer fails under unchanged gates"
    return "negative result is a bounded exclusion, not null evidence"


def _status(decision: str, spec: dict[str, Any]) -> str:
    if not decision:
        return "missing"
    if any(marker in decision for marker in spec["negative_if"]):
        return "interpretable_negative"
    if "replicated_all" in decision or "passed" in decision:
        return "positive"
    if "incomplete" in decision:
        return "incomplete"
    return "completed_unclassified"


def _row(spec: dict[str, Any]) -> dict[str, Any]:
    data = _read_json(spec["path"])
    decision = _decision(data)
    passed, total = _counts(data)
    best = _best_row(data)
    signatures = _gate_signatures(data)
    return {
        "block": spec["block"],
        "model": spec["model"],
        "experiment": spec["experiment"],
        "status": _status(decision, spec),
        "decision": decision or "missing_decision_file",
        "passed": passed,
        "total": total,
        "failure_signature": ";".join(signatures),
        "mechanism_diagnosis": _diagnosis_from_signatures(signatures),
        "target_budget": _fmt(
            _first_value(
                best,
                [
                    "target_simplex_budget_effect",
                    "evaluation_target_simplex_budget_effect",
                    "target_budget_effect",
                ],
                "",
            )
        ),
        "max_control_budget": _fmt(
            _first_value(best, ["max_control_budget_effect", "evaluation_max_control_budget_effect"], "")
        ),
        "budget_gap": _fmt(
            _first_value(best, ["target_minus_max_control_budget", "evaluation_target_minus_max_control_budget"], "")
        ),
        "target_argmax": _fmt(
            _first_value(
                best,
                [
                    "target_simplex_argmax_success_rate",
                    "evaluation_target_simplex_argmax_success_rate",
                    "target_argmax_success_rate",
                ],
                "",
            )
        ),
        "max_control_argmax": _fmt(
            _first_value(best, ["max_control_argmax_success_rate", "evaluation_max_control_argmax_success_rate"], "")
        ),
        "argmax_gap": _fmt(
            _first_value(best, ["target_minus_max_control_argmax", "evaluation_target_minus_max_control_argmax"], "")
        ),
        "leak_rate": _fmt(
            _first_value(best, ["target_simplex_leak_rate", "evaluation_target_simplex_leak_rate", "target_leak_rate"], "")
        ),
        "attack_closed": spec["attack_closed"],
        "positive_interpretation": spec["positive_interpretation"],
        "paper_claim": spec["paper_claim"],
        "forbidden_claim": spec["forbidden_claim"],
        "artifact": str(spec["path"]),
    }


def _stage25_live_row() -> dict[str, Any] | None:
    final_decision = (
        ALL_MODEL_DIR
        / "qwen25_7b_instruct/stage25_functional_answer_simplex/"
        "stage25_functional_answer_simplex_model_family_decision.json"
    )
    if final_decision.exists():
        data = _read_json(final_decision)
        passed, total = _counts(data)
        best = _best_row(data)
        signatures = _gate_signatures(data)
        return {
            "block": "within_reference_functional_stability",
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "experiment": "self_functional_layer_sweep",
            "status": "positive" if str(passed) == str(total) and passed not in {"", "0"} else "completed_unclassified",
            "decision": _decision(data),
            "passed": passed,
            "total": total,
            "failure_signature": ";".join(signatures),
            "mechanism_diagnosis": _diagnosis_from_signatures(signatures),
            "target_budget": _fmt(_first_value(best, ["target_simplex_budget_effect"], "")),
            "max_control_budget": _fmt(_first_value(best, ["max_control_budget_effect"], "")),
            "budget_gap": _fmt(_first_value(best, ["target_minus_max_control_budget"], "")),
            "target_argmax": _fmt(_first_value(best, ["target_simplex_argmax_success_rate"], "")),
            "max_control_argmax": _fmt(_first_value(best, ["max_control_argmax_success_rate"], "")),
            "argmax_gap": _fmt(_first_value(best, ["target_minus_max_control_argmax"], "")),
            "leak_rate": _fmt(_first_value(best, ["target_simplex_leak_rate"], "")),
            "attack_closed": "7B Instruct answer-simplex rows only work at one fixed layer",
            "positive_interpretation": "within the reference checkpoint, the answer-simplex geometry is functionally stable across selected late layers",
            "paper_claim": "same-checkpoint functional stability, not model-family transfer",
            "forbidden_claim": "broad transfer to other checkpoints",
            "artifact": str(final_decision),
        }

    partial = Path(
        "runs/all_model_all_experiments_20260718/qwen25_7b_instruct/"
        "stage25_functional_answer_simplex/stage20_readout_subspace_effects.partial.csv"
    )
    if not partial.exists():
        return None
    n_rows = max(0, sum(1 for _ in partial.open(encoding="utf-8")) - 1)
    return {
        "block": "within_reference_functional_stability",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "self_functional_layer_sweep",
        "status": "running_non_evidence",
        "decision": "partial_csv_only",
        "passed": "",
        "total": "",
        "failure_signature": "incomplete_coverage",
        "mechanism_diagnosis": f"running partial row count {n_rows}/3840; use only as execution status",
        "target_budget": "",
        "max_control_budget": "",
        "budget_gap": "",
        "target_argmax": "",
        "max_control_argmax": "",
        "argmax_gap": "",
        "leak_rate": "",
        "attack_closed": "none yet; partial rows are non-evidence",
        "positive_interpretation": "if complete audit passes, it supports same-checkpoint functional stability",
        "paper_claim": "no scientific claim until final decision JSON exists",
        "forbidden_claim": "partial rows as evidence",
        "artifact": str(partial),
    }


def _stage33_self_anchor_row() -> dict[str, Any] | None:
    final_decision = (
        ALL_MODEL_DIR
        / "qwen25_7b_instruct/stage33_anchor/"
        "stage33_high_capacity_anchor_decision.json"
    )
    if not final_decision.exists():
        return None
    data = _read_json(final_decision)
    passed, total = _counts(data)
    best = _best_row(data)
    signatures = _gate_signatures(data)
    return {
        "block": "within_reference_anchor_rerun",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "self_anchor_rerun",
        "status": "positive" if str(passed) == str(total) and passed not in {"", "0"} else "completed_unclassified",
        "decision": _decision(data),
        "passed": passed,
        "total": total,
        "failure_signature": ";".join(signatures),
        "mechanism_diagnosis": _diagnosis_from_signatures(signatures),
        "target_budget": _fmt(_first_value(best, ["target_simplex_budget_effect"], "")),
        "max_control_budget": _fmt(_first_value(best, ["max_control_budget_effect"], "")),
        "budget_gap": _fmt(_first_value(best, ["target_minus_max_control_budget"], "")),
        "target_argmax": _fmt(_first_value(best, ["target_simplex_argmax_success_rate"], "")),
        "max_control_argmax": _fmt(_first_value(best, ["max_control_argmax_success_rate"], "")),
        "argmax_gap": _fmt(_first_value(best, ["target_minus_max_control_argmax"], "")),
        "leak_rate": _fmt(_first_value(best, ["target_simplex_leak_rate"], "")),
        "attack_closed": "the 7B Instruct positive is only a one-off runner or audit artifact",
        "positive_interpretation": "within the reference checkpoint, the high-capacity anchor rerun reproduces all named rows under unchanged gates",
        "paper_claim": "same-checkpoint anchor-rerun stability, not second-model transfer",
        "forbidden_claim": "broad transfer to other checkpoints",
        "artifact": str(final_decision),
    }


def _taxonomy_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["mechanism_diagnosis"], []).append(row)
    out = []
    for diagnosis, group in sorted(grouped.items()):
        out.append(
            {
                "mechanism_diagnosis": diagnosis,
                "n_rows": str(len(group)),
                "examples": "; ".join(
                    f"{row['model']}::{row['experiment']}" for row in group[:4]
                ),
                "paper_use": _paper_use_for_diagnosis(diagnosis),
            }
        )
    return out


def _write_signature_panel(rows: list[dict[str, Any]], output_path: Path) -> str:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except Exception as exc:  # pragma: no cover - optional figure output
        return f"skipped: {exc}"

    signature_order = [
        "gate_passed_functional_stability",
        "gate_passed_anchor_rerun",
        "replication_gate_failed",
        "target_budget_weak",
        "specificity_budget_failed",
        "control_budget_ge_target",
        "argmax_failed",
        "specificity_argmax_failed",
        "control_argmax_ge_target",
        "leak_failed",
        "localization_failed",
        "path_not_found",
        "promotion_gate_failed",
        "non_promoted_boundary",
    ]
    row_labels = [
        f"{row['model'].replace('Qwen/', '').replace('deepseek-ai/', '')}\n{row['experiment']}"
        for row in rows
    ]
    matrix: list[list[int]] = []
    for row in rows:
        signatures = set(str(row["failure_signature"]).split(";"))
        line = []
        for signature in signature_order:
            if signature not in signatures:
                line.append(0)
            elif signature.startswith("gate_passed"):
                line.append(2)
            else:
                line.append(1)
        matrix.append(line)

    width = max(12, len(signature_order) * 0.78)
    height = max(6, len(rows) * 0.42)
    fig, ax = plt.subplots(figsize=(width, height))
    ax.imshow(matrix, aspect="auto", cmap=ListedColormap(["#f4f4f4", "#c62828", "#2e7d32"]), vmin=0, vmax=2)
    ax.set_xticks(range(len(signature_order)))
    ax.set_xticklabels([sig.replace("_", "\n") for sig in signature_order], fontsize=7)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_title("Typed answer-interface boundary: positive anchor and failure signatures", fontsize=12)
    for i, row in enumerate(rows):
        if row["status"] == "positive":
            ax.get_yticklabels()[i].set_color("#2e7d32")
            ax.get_yticklabels()[i].set_fontweight("bold")
    ax.set_xlabel("gate signature")
    ax.set_ylabel("audited result")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return "written"


def _paper_use_for_diagnosis(diagnosis: str) -> str:
    mapping = {
        "effect exists but is not channel-specific": "shows why raw intervention effect is not enough; controls define identifiability",
        "intervention changes off-policy channels too strongly": "supports leak-boundary claim and blocks causal-controller language",
        "matched controls explain the apparent target effect": "supports specificity-boundary claim",
        "positive same-checkpoint anchor rerun": "use as same-checkpoint robustness evidence, not model-family transfer",
        "target channel does not reliably cross the answer boundary": "supports flip-budget account of failed steering or transfer",
        "not enough completed rows for scientific promotion": "reproducibility status only; keep out of claims",
        "tested internal localization object is too narrow": "keeps mechanism at answer-interface level",
        "transfer fails under unchanged gates": "supports capacity/checkpoint/interface boundary map",
        "negative result is a bounded exclusion, not null evidence": "use only with explicit artifact and forbidden claim",
    }
    return mapping.get(diagnosis, "use as bounded mechanism diagnostic with explicit claim boundary")


def _thesis_rows() -> list[dict[str, str]]:
    return [
        {
            "slot": "one_sentence",
            "text": "False-belief answers in LLMs are not identified by accuracy or probe readability; they are selected at a typed answer interface whose geometry is real and same-checkpoint stable in named Qwen2.5-7B-Instruct rows but fails under controlled scale, checkpoint, compression, and decoder-family tests.",
        },
        {
            "slot": "primitive_shift",
            "text": "The unit of analysis changes from hidden belief direction to typed answer-channel identifiability boundary.",
        },
        {
            "slot": "why_negatives_are_positive",
            "text": "A negative row is counted as contribution only when it closes a concrete overclaim under matched controls: portability, wrong-layer rescue, eligibility rescue, shared-basis compression, high-capacity anchor transfer, or decoder-family generality.",
        },
        {
            "slot": "oral_risk_boundary",
            "text": "The paper should claim mechanism-boundary evidence, not internal-causal belief control.",
        },
    ]


def _markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        values = [str(row.get(field, "")).replace("\n", " ") for field in fields]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _report(rows: list[dict[str, Any]], taxonomy: list[dict[str, str]]) -> str:
    counts = Counter(row["status"] for row in rows)
    block_counts = Counter(row["block"] for row in rows if row["status"] == "interpretable_negative")
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# Negative Results as Positive Contribution",
        "",
        f"Generated: `{generated_at}`",
        "",
        "## Direct Verdict",
        "",
        "- Decision: `negative_results_promoted_to_interpretable_boundary_contribution`",
        "- Readiness: `paper_facing_oral_shaped_boundary_not_internal_causal_oral_ready`",
        "- Mother object: `typed answer-channel identifiability boundary`",
        f"- Row status counts: `{dict(counts)}`",
        f"- Interpretable negative blocks: `{dict(block_counts)}`",
        "- Figure artifact: `negative_result_failure_signature_panel.png`",
        "",
        "## Not About X, About Y",
        "",
        "不是在证明所有模型都失败，也不是把 replication failure 包装成成功。现在的论文对象是：在什么条件下 readable belief 不能被升级为 portable answer control。",
        "",
        "这使负结果变成正贡献的条件很严格：每个负结果必须关闭一个具体替代解释，并且不能越界成 universal absence claim。",
        "",
        "## Thesis Upgrade",
        "",
    ]
    lines.extend(_markdown_table(_thesis_rows(), ["slot", "text"]))
    lines.extend(
        [
            "",
            "## Failure-Signature Taxonomy",
            "",
        ]
    )
    lines.extend(_markdown_table(taxonomy, ["mechanism_diagnosis", "n_rows", "examples", "paper_use"]))
    lines.extend(
        [
            "",
            "## Negative-to-Positive Ledger",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            rows,
            [
                "block",
                "model",
                "experiment",
                "status",
                "decision",
                "passed",
                "total",
                "failure_signature",
                "mechanism_diagnosis",
                "budget_gap",
                "argmax_gap",
                "leak_rate",
                "attack_closed",
                "positive_interpretation",
                "paper_claim",
                "forbidden_claim",
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Paper Rewrite Rule",
            "",
            "主文不要按实验编号写。按下面四步写：",
            "",
            "1. Accuracy and probe readability are non-identifying.",
            "2. Matched controls reveal typed answer-channel boundaries.",
            "3. Named Qwen2.5-7B-Instruct rows are the positive anchor.",
            "4. Negative transfer/compression/anchor rows are the boundary map that prevents overclaiming.",
            "",
            "## Allowed Claim",
            "",
            "```text",
            "We identify a typed answer-interface boundary for false-belief answering: named Qwen2.5-7B-Instruct rows are stable under held-out, answer-simplex, same-checkpoint functional-layer, and same-checkpoint anchor-rerun controls, but the same claimed controller is not portable under repaired scale, checkpoint, compression, and decoder-family tests.",
            "```",
            "",
            "## Forbidden Claims",
            "",
            "- broad model-family transfer",
            "- portable causal belief controller",
            "- policy-channel mediation",
            "- complete writer localization",
            "- all small, base, VL, or high-capacity text models lack related geometry",
            "- partial/running rows as scientific evidence",
            "",
            "## Next Experiment Design",
            "",
            "| priority | experiment | why it follows from the negative map | promotion rule |",
            "| --- | --- | --- | --- |",
            "| P0 | promote Qwen2.5-7B-Instruct self functional stability and anchor rerun into Figure 1D | uses the completed 3/3 self-sweep and 3/3 self-anchor rerun as the positive side of the boundary map | report as same-checkpoint stability, explicitly not model-family transfer |",
            "| P0 | per-anchor failure-signature figure | makes negative rows interpretable rather than a flat 0/3 table | each negative anchor labeled by leak / specificity / budget / argmax failure |",
            "| P1 | learned row-local causal subspace, not shared rank-3 | responds to shared-basis negative without returning to old final-token direction | learned subspace beats random, orthogonal, and wrong-channel controls on held-out items |",
            "| P1 | instruction-tuning contrast inside Qwen2.5-7B | explains base negative versus instruct positive | same architecture, same rows, only alignment boundary differs under identical gates |",
            "",
            "## Output Files",
            "",
            "- `negative_to_positive_ledger.csv`",
            "- `failure_signature_taxonomy.csv`",
            "- `negative_result_failure_signature_panel.png`",
            "- `negative_results_as_positive_contribution_decision.json`",
            "- `negative_results_as_positive_contribution_zh.md`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    rows = [_row(spec) for spec in NEGATIVE_OBJECTS]
    live = _stage25_live_row()
    if live:
        rows.append(live)
    anchor_rerun = _stage33_self_anchor_row()
    if anchor_rerun:
        rows.append(anchor_rerun)
    taxonomy = _taxonomy_rows(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "negative_to_positive_ledger.csv", rows)
    _write_csv(OUT_DIR / "failure_signature_taxonomy.csv", taxonomy)
    _write_csv(OUT_DIR / "thesis_upgrade.csv", _thesis_rows())
    signature_panel_status = _write_signature_panel(
        rows, OUT_DIR / "negative_result_failure_signature_panel.png"
    )
    _write_text(OUT_DIR / "negative_results_as_positive_contribution_zh.md", _report(rows, taxonomy))
    decision = {
        "decision": "negative_results_promoted_to_interpretable_boundary_contribution",
        "readiness": "paper_facing_oral_shaped_boundary_not_internal_causal_oral_ready",
        "readiness_tier": "paper_facing_oral_shaped_boundary_not_internal_causal_oral_ready",
        "mother_object": "typed_answer_channel_identifiability_boundary",
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "diagnosis_counts": dict(Counter(row["mechanism_diagnosis"] for row in rows)),
        "signature_panel_status": signature_panel_status,
        "output_files": [
            "negative_to_positive_ledger.csv",
            "failure_signature_taxonomy.csv",
            "negative_result_failure_signature_panel.png",
            "negative_results_as_positive_contribution_decision.json",
            "negative_results_as_positive_contribution_zh.md",
        ],
        "allowed_claim": (
            "Named Qwen2.5-7B-Instruct answer-interface rows are stable under "
            "same-model functional and anchor-rerun controls, while negative "
            "transfer/compression/anchor rows form an interpretable boundary map "
            "under unchanged gates."
        ),
        "forbidden_claims": [
            "broad model-family transfer",
            "portable causal belief controller",
            "policy-channel mediation",
            "complete writer localization",
            "universal absence claims",
            "partial rows as evidence",
        ],
    }
    _write_json(OUT_DIR / "negative_results_as_positive_contribution_decision.json", decision)
    print(f"wrote negative-result positive contribution pack to {OUT_DIR}")


if __name__ == "__main__":
    main()
