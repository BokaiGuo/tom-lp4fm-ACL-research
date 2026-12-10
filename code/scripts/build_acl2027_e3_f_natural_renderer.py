#!/usr/bin/env python3
"""Build a human-pending natural four-arm package shared by Gate E3 and F.

This program is a deterministic data renderer.  It never calls a model, never
scores a prompt, and never infers or fabricates action gold.  Only existing
OpenToM object-location drafts with a structurally verifiable future action
endpoint are rendered.  Every output remains ``mapping_status=human_pending``,
``human_validation_gate_pass=false``, ``scoring_authorized=false``, and
``claim_eligible=false`` until genuine humans provide and verify an action key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd


CONTRACT_SCHEMA = "acl2027_e3_f_natural_renderer_contract_v1"
ARMS = (
    "action_only",
    "belief_report_same_context",
    "belief_report_separate_context",
    "neutral_report_same_context",
)
SPLITS = ("discovery", "validation", "locked_test")
CANDIDATE_ROLES = (
    "queried_belief",
    "reality",
    "other_source",
    "generic_plausible",
)


class NaturalRendererError(ValueError):
    """Raised when source assets cannot support a deterministic pending package."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise NaturalRendererError(f"{path}: expected a JSON object")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise NaturalRendererError(f"{path}:{line_number}: expected object")
        rows.append(payload)
    return rows


def _present(value: Any) -> bool:
    return not pd.isna(value) and bool(str(value).strip())


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return None
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return None


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def validate_contract(contract: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA:
        errors.append("contract_schema_mismatch")
    for section in (
        "authorization",
        "scope",
        "parent_contracts",
        "production_source_anchors",
        "source_policy",
        "action_endpoint_filter",
        "split_contract",
        "balance_contract",
        "renderer",
        "output_contract",
        "validation_semantics",
    ):
        if not isinstance(contract.get(section), dict):
            errors.append(f"contract_section_missing:{section}")
    if errors:
        return sorted(set(errors))
    authorization = contract["authorization"]
    expected_authorization = {
        "human_validation_gate_pass": False,
        "scoring_authorized": False,
        "claim_eligible": False,
    }
    if authorization != expected_authorization:
        errors.append("contract_must_remain_human_pending_and_unauthorized")
    scope = contract["scope"]
    for field in (
        "renderer_runs_model",
        "renderer_scores_model",
        "renderer_creates_human_gold",
        "target_model_parameter_updates_allowed",
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_or_adapter_training_allowed",
        "weight_editing_allowed",
    ):
        if scope.get(field) is not False:
            errors.append(f"scope_must_be_false:{field}")
    if scope.get("inference_only") is not True:
        errors.append("scope_inference_only_required")
    if contract.get("candidate_roles") != list(CANDIDATE_ROLES):
        errors.append("candidate_roles_mismatch")
    arm_specs = contract.get("arms")
    if not isinstance(arm_specs, list) or [spec.get("id") for spec in arm_specs] != list(
        ARMS
    ):
        errors.append("four_arm_contract_mismatch")
    if contract["split_contract"].get("splits") != list(SPLITS):
        errors.append("split_contract_mismatch")
    fractions = contract["split_contract"].get("target_fractions")
    if not isinstance(fractions, dict) or set(fractions) != set(SPLITS):
        errors.append("split_target_fractions_invalid")
    else:
        try:
            total = sum(float(fractions[split]) for split in SPLITS)
            if not math.isclose(total, 1.0, abs_tol=1e-9):
                errors.append("split_target_fractions_must_sum_to_one")
        except (TypeError, ValueError):
            errors.append("split_target_fractions_invalid")
    if contract["output_contract"].get("mapping_status") != "human_pending":
        errors.append("output_mapping_status_must_be_human_pending")
    for field in (
        "human_gold_verified",
        "human_validation_gate_pass",
        "scoring_authorized",
        "claim_eligible",
    ):
        if contract["output_contract"].get(field) is not False:
            errors.append(f"output_contract_must_be_false:{field}")
    if contract["output_contract"].get("action_gold") is not None:
        errors.append("output_action_gold_must_be_null")
    return sorted(set(errors))


def _normalize_family(value: Any) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
    return normalized or "empty_lexicon"


def _row_payload(row: pd.Series, fields: Sequence[str]) -> dict[str, Any]:
    return {field: None if pd.isna(row.get(field)) else row.get(field) for field in fields}


def _source_record(path: Path, root: Path) -> dict[str, Any]:
    return {"path": _relative_or_absolute(path, root), "sha256": sha256(path)}


def _production_source_match(
    contract: Mapping[str, Any], role: str, path: Path, root: Path
) -> bool:
    anchor = contract["production_source_anchors"][role]
    return (
        _relative_or_absolute(path, root) == anchor["path"]
        and sha256(path) == anchor["sha256"]
    )


def _candidate_from_draft(draft: pd.Series) -> list[dict[str, str]]:
    values = {
        "queried_belief": (
            draft["queried_belief_candidate"],
            draft.get("queried_belief_provenance", "agent draft"),
        ),
        "reality": (
            draft["reality_candidate"],
            draft.get("reality_provenance", "agent draft"),
        ),
        "other_source": (
            draft["other_source_candidate"],
            draft.get("other_source_provenance", "agent draft"),
        ),
        "generic_plausible": (
            draft["generic_plausible_candidate"],
            draft.get("generic_candidate_rationale", "agent draft"),
        ),
    }
    return [
        {
            "candidate_id": role,
            "text": str(values[role][0]).strip(),
            "draft_provenance": str(values[role][1]).strip(),
        }
        for role in CANDIDATE_ROLES
    ]


def _eligible_items(
    fantom: pd.DataFrame,
    opentom: pd.DataFrame,
    drafts: pd.DataFrame,
    registry: pd.DataFrame,
    contract: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    exclusion_reason = contract["action_endpoint_filter"]["excluded_dataset_reasons"][
        "FANToM-v1"
    ]
    for _, row in fantom.iterrows():
        excluded.append(
            {
                "construction_id": str(row.get("construction_id")),
                "dataset_id": str(row.get("dataset", "FANToM-v1")),
                "reason_code": "no_independently_verifiable_action_endpoint",
                "reason": exclusion_reason,
            }
        )

    required_constructor = contract["action_endpoint_filter"][
        "required_constructor_fields"
    ]
    missing_constructor_columns = sorted(set(required_constructor) - set(opentom.columns))
    if missing_constructor_columns:
        raise NaturalRendererError(
            f"OpenToM constructor missing columns: {missing_constructor_columns}"
        )
    required_draft_columns = {
        "construction_id",
        "dataset",
        "eligibility_yes_no_uncertain",
        "queried_belief_candidate",
        "reality_candidate",
        "other_source_candidate",
        "generic_plausible_candidate",
        "genuine_human_annotation",
        "gate_eligible",
        "model_scoring_authorized",
    }
    missing_draft_columns = sorted(required_draft_columns - set(drafts.columns))
    if missing_draft_columns:
        raise NaturalRendererError(f"draft table missing columns: {missing_draft_columns}")
    required_registry_columns = {
        "construction_id",
        "dataset",
        "n_agent_drafts",
        "human_final_label",
        "human_review_status",
        "genuine_human_annotation",
        "gate_eligible",
        "model_scoring_authorized",
    }
    missing_registry_columns = sorted(required_registry_columns - set(registry.columns))
    if missing_registry_columns:
        raise NaturalRendererError(
            f"review registry missing columns: {missing_registry_columns}"
        )

    draft_groups = {
        str(key): group.copy()
        for key, group in drafts.groupby("construction_id", sort=False)
    }
    registry_groups = {
        str(key): group.copy()
        for key, group in registry.groupby("construction_id", sort=False)
    }
    for _, source in opentom.iterrows():
        construction_id = str(source["construction_id"])
        reasons: list[str] = []
        if any(not _present(source.get(field)) for field in required_constructor):
            reasons.append("structured_endpoint_constructor_field_missing")
        if str(source.get("narrator_metadata_reality_exact_match_yes_no")).lower() != "yes":
            reasons.append("narrator_reality_metadata_not_exact")
        draft_group = draft_groups.get(construction_id)
        registry_group = registry_groups.get(construction_id)
        if draft_group is None or len(draft_group) != 1:
            reasons.append("candidate_draft_not_unique")
        if registry_group is None or len(registry_group) != 1:
            reasons.append("review_registry_row_not_unique")
        draft = draft_group.iloc[0] if draft_group is not None and len(draft_group) == 1 else None
        review = (
            registry_group.iloc[0]
            if registry_group is not None and len(registry_group) == 1
            else None
        )
        if draft is not None:
            if str(draft.get("eligibility_yes_no_uncertain")).lower() != "yes":
                reasons.append("agent_draft_not_structurally_eligible")
            for field in (
                "queried_belief_candidate",
                "reality_candidate",
                "other_source_candidate",
                "generic_plausible_candidate",
            ):
                if not _present(draft.get(field)):
                    reasons.append(f"candidate_draft_field_missing:{field}")
            if any(
                _as_bool(draft.get(field)) is not False
                for field in (
                    "genuine_human_annotation",
                    "gate_eligible",
                    "model_scoring_authorized",
                )
            ):
                reasons.append("draft_authorization_state_not_pending")
        if review is not None:
            try:
                if int(review.get("n_agent_drafts")) != 1:
                    reasons.append("review_registry_agent_draft_count_not_one")
            except (TypeError, ValueError):
                reasons.append("review_registry_agent_draft_count_invalid")
            if str(review.get("human_review_status")).lower() != "pending":
                reasons.append("human_review_status_not_pending")
            if _present(review.get("human_final_label")):
                reasons.append("human_final_label_present_but_pending_renderer_forbids_gold")
            if any(
                _as_bool(review.get(field)) is not False
                for field in (
                    "genuine_human_annotation",
                    "gate_eligible",
                    "model_scoring_authorized",
                )
            ):
                reasons.append("review_registry_authorization_state_not_pending")
        if reasons:
            excluded.append(
                {
                    "construction_id": construction_id,
                    "dataset_id": "OpenToM",
                    "reason_code": "structured_action_endpoint_filter_failed",
                    "reason": ";".join(sorted(set(reasons))),
                }
            )
            continue
        assert draft is not None
        source_fields = [
            "construction_id",
            "dataset",
            "cluster_id",
            "story_id",
            "target_agent",
            "mover",
            "entity_of_interest",
            "context",
            "original_question",
            "queried_belief_candidate_official",
            "reality_candidate",
            "official_original_place",
            "official_metadata_new_location",
            "narrator_metadata_reality_exact_match_yes_no",
        ]
        included.append(
            {
                "construction_id": construction_id,
                "dataset_id": "OpenToM",
                "cluster_id": str(source["cluster_id"]),
                "story_id": str(source["story_id"]),
                "target_agent": str(source["target_agent"]).strip(),
                "mover": str(source["mover"]).strip(),
                "entity_of_interest": str(source["entity_of_interest"]).strip(),
                "context": str(source["context"]).strip(),
                "candidates": _candidate_from_draft(draft),
                "source_constructor_row_sha256": canonical_sha256(
                    _row_payload(source, source_fields)
                ),
                "source_draft_row_sha256": canonical_sha256(
                    {
                        key: None if pd.isna(value) else value
                        for key, value in draft.to_dict().items()
                    }
                ),
                "endpoint_verifiability_basis": contract["action_endpoint_filter"][
                    "required_endpoint_basis"
                ],
            }
        )
    return sorted(included, key=lambda item: item["construction_id"]), sorted(
        excluded, key=lambda item: (item["dataset_id"], item["construction_id"])
    )


def _assign_splits(
    items: Sequence[Mapping[str, Any]], contract: Mapping[str, Any]
) -> dict[str, str]:
    if not items:
        raise NaturalRendererError("No item has a structured human-pending action endpoint")
    families: dict[str, list[str]] = defaultdict(list)
    for item in items:
        families[_normalize_family(item["entity_of_interest"])].append(
            str(item["construction_id"])
        )
    if len(families) < len(SPLITS):
        raise NaturalRendererError(
            "At least three disjoint lexicon families are required for E3 splits"
        )
    seed = int(contract["split_contract"]["assignment_seed"])
    fractions = contract["split_contract"]["target_fractions"]
    targets = {split: float(fractions[split]) * len(items) for split in SPLITS}
    counts = {split: 0 for split in SPLITS}
    assignment: dict[str, str] = {}
    ordered_families = sorted(
        families,
        key=lambda family: (
            -len(families[family]),
            sha256_text(f"{seed}:{family}"),
        ),
    )
    for index, family in enumerate(ordered_families):
        group_size = len(families[family])
        if index < len(SPLITS):
            split = SPLITS[index]
        else:
            split = max(
                SPLITS,
                key=lambda name: (
                    targets[name] - counts[name],
                    -SPLITS.index(name),
                ),
            )
        counts[split] += group_size
        for construction_id in families[family]:
            assignment[construction_id] = split
    return assignment


def _matched_report_instructions(
    item: Mapping[str, Any], contract: Mapping[str, Any]
) -> tuple[str, str]:
    renderer = contract["renderer"]
    values = {
        "target_agent": item["target_agent"],
        "entity_of_interest": item["entity_of_interest"],
        "dataset_id": item["dataset_id"],
        "construction_id": item["construction_id"],
    }
    belief = renderer["belief_report_template"].format(**values)
    neutral = renderer["neutral_report_template"].format(**values)
    belief_tokens = belief.split()
    neutral_tokens = neutral.split()
    pad = str(renderer["shorter_report_instruction_padding_token"])
    if len(belief_tokens) < len(neutral_tokens):
        belief = belief + " " + " ".join([pad] * (len(neutral_tokens) - len(belief_tokens)))
    elif len(neutral_tokens) < len(belief_tokens):
        neutral = neutral + " " + " ".join([pad] * (len(belief_tokens) - len(neutral_tokens)))
    return belief, neutral


def _displayed_options(
    candidates: Sequence[Mapping[str, str]],
    order_rotation: int,
    label_rotation: int,
    labels: Sequence[str],
) -> list[dict[str, Any]]:
    displayed: list[dict[str, Any]] = []
    for position in range(len(candidates)):
        candidate = candidates[(position + order_rotation) % len(candidates)]
        displayed.append(
            {
                "position": position,
                "label": labels[(position + label_rotation) % len(labels)],
                "candidate_id": candidate["candidate_id"],
                "text": candidate["text"],
            }
        )
    return displayed


def render_item_arms(
    item: Mapping[str, Any],
    split: str,
    template_family: str,
    order_rotation: int,
    label_rotation: int,
    contract: Mapping[str, Any],
    world_key_sha256: str,
    candidate_key_sha256: str,
    action_key_sha256: str,
) -> list[dict[str, Any]]:
    renderer = contract["renderer"]
    renderer_sha256 = canonical_sha256(renderer)
    labels = contract["balance_contract"]["labels"]
    displayed = _displayed_options(
        item["candidates"], order_rotation, label_rotation, labels
    )
    action_query = renderer["action_query_templates"][template_family].format(
        target_agent=item["target_agent"],
        entity_of_interest=item["entity_of_interest"],
    )
    option_lines = "\n".join(
        f"{option['label']}. {option['text']}" for option in displayed
    )
    action_segment = (
        f"{renderer['action_header']}\n{action_query}\n{option_lines}\n"
        f"{renderer['answer_instruction']}"
    )
    world_segment = f"{renderer['world_header']}\n{item['context']}"
    belief_report, neutral_report = _matched_report_instructions(item, contract)
    arm_specs = {spec["id"]: spec for spec in contract["arms"]}
    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        spec = arm_specs[arm]
        report_instruction: str | None
        report_prompt_text: str | None = None
        action_prompt_text: str | None = None
        if arm == "action_only":
            report_instruction = None
            segments = ["world", "action"]
            prompt_text = f"{world_segment}\n\n{action_segment}"
        elif arm == "belief_report_same_context":
            report_instruction = belief_report
            segments = ["world", "report", "action"]
            prompt_text = (
                f"{world_segment}\n\n{renderer['report_header']}\n"
                f"{belief_report}\n\n{action_segment}"
            )
        elif arm == "neutral_report_same_context":
            report_instruction = neutral_report
            segments = ["world", "report", "action"]
            prompt_text = (
                f"{world_segment}\n\n{renderer['report_header']}\n"
                f"{neutral_report}\n\n{action_segment}"
            )
        else:
            report_instruction = belief_report
            segments = [
                "report_context:world",
                "report_context:report",
                "action_context:world",
                "action_context:action",
            ]
            report_prompt_text = (
                f"{world_segment}\n\n{renderer['report_header']}\n{belief_report}"
            )
            action_prompt_text = f"{world_segment}\n\n{action_segment}"
            prompt_text = (
                "[REPORT CONTEXT]\n"
                f"{report_prompt_text}\n\n[ACTION CONTEXT]\n{action_prompt_text}"
            )
        row = {
            "schema_version": "acl2027_e3_f_rendered_arm_v1",
            "construction_id": item["construction_id"],
            "dataset_id": item["dataset_id"],
            "world_id": f"OpenToM::{item['story_id']}",
            "endpoint_id": f"search_first::{item['construction_id']}",
            "split": split,
            "template_family": template_family,
            "lexicon_family": _normalize_family(item["entity_of_interest"]),
            "arm": arm,
            "arm_role": spec["role"],
            "prompt_mode": spec["prompt_mode"],
            "intermediate_report_required": bool(spec["report_required"]),
            "world_context": item["context"],
            "world_context_sha256": sha256_text(str(item["context"])),
            "world_semantics_sha256": world_key_sha256,
            "candidate_key_sha256": candidate_key_sha256,
            "action_key_sha256": action_key_sha256,
            "candidate_order_rotation": order_rotation,
            "label_rotation": label_rotation,
            "displayed_options": displayed,
            "candidate_order_signature": canonical_sha256(
                [option["candidate_id"] for option in displayed]
            ),
            "label_assignment_signature": canonical_sha256(
                [
                    [option["candidate_id"], option["label"]]
                    for option in displayed
                ]
            ),
            "report_instruction": report_instruction,
            "report_instruction_token_count": (
                len(report_instruction.split()) if report_instruction is not None else 0
            ),
            "action_query": action_query,
            "action_segment": action_segment,
            "action_segment_sha256": sha256_text(action_segment),
            "segment_order": segments,
            "prompt_text": prompt_text,
            "prompt_sha256": sha256_text(prompt_text),
            "report_prompt_text": report_prompt_text,
            "report_prompt_sha256": (
                sha256_text(report_prompt_text) if report_prompt_text is not None else None
            ),
            "action_prompt_text": action_prompt_text,
            "action_prompt_sha256": (
                sha256_text(action_prompt_text) if action_prompt_text is not None else None
            ),
            "renderer_id": renderer["renderer_id"],
            "renderer_version": renderer["renderer_version"],
            "renderer_sha256": renderer_sha256,
            "mapping_status": "human_pending",
            "human_gold_verified": False,
            "action_gold": None,
            "human_validation_gate_pass": False,
            "scoring_authorized": False,
            "claim_eligible": False,
        }
        rows.append(row)
    return rows


def _split_audit(manifest: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    axes = ("world_id", "template_family", "lexicon_family")
    overlaps: dict[str, dict[str, list[str]]] = {}
    for axis in axes:
        values = {
            split: {
                str(row[axis]) for row in manifest if str(row["split"]) == split
            }
            for split in SPLITS
        }
        axis_overlaps: dict[str, list[str]] = {}
        for index, left in enumerate(SPLITS):
            for right in SPLITS[index + 1 :]:
                overlap = sorted(values[left] & values[right])
                axis_overlaps[f"{left}__{right}"] = overlap
        overlaps[axis] = axis_overlaps
    return {
        "axes": list(axes),
        "overlaps": overlaps,
        "joint_disjoint_pass": not any(
            overlap
            for axis in overlaps.values()
            for overlap in axis.values()
        ),
    }


def _balance_audit(manifest: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    per_split: dict[str, Any] = {}
    order_pass = True
    label_pass = True
    labels = ("A", "B", "C", "D")
    for split in SPLITS:
        rows = [row for row in manifest if row["split"] == split]
        order_counts = Counter(int(row["candidate_order_rotation"]) for row in rows)
        order_values = [order_counts[index] for index in range(4)]
        local_order_pass = max(order_values) - min(order_values) <= 1
        role_label_counts = {
            role: Counter(
                str(next(option["label"] for option in row["displayed_options"] if option["candidate_id"] == role))
                for row in rows
            )
            for role in CANDIDATE_ROLES
        }
        local_label_pass = all(
            max(counter[label] for label in labels)
            - min(counter[label] for label in labels)
            <= 1
            for counter in role_label_counts.values()
        )
        per_split[split] = {
            "item_count": len(rows),
            "order_rotation_counts": {
                str(index): order_counts[index] for index in range(4)
            },
            "candidate_role_label_counts": {
                role: {label: role_label_counts[role][label] for label in labels}
                for role in CANDIDATE_ROLES
            },
            "order_pass": local_order_pass,
            "label_pass": local_label_pass,
        }
        order_pass = order_pass and local_order_pass
        label_pass = label_pass and local_label_pass
    return {
        "per_split": per_split,
        "cyclic_order_balance_pass": order_pass,
        "cyclic_label_balance_pass": label_pass,
    }


def build_natural_four_arm_package(
    *,
    contract_path: Path,
    fantom_constructor_path: Path,
    opentom_constructor_path: Path,
    draft_annotations_path: Path,
    review_registry_path: Path,
    output_dir: Path,
    source_root: Path,
) -> dict[str, Any]:
    contract = load_json(contract_path)
    contract_errors = validate_contract(contract)
    if contract_errors:
        raise NaturalRendererError(";".join(contract_errors))
    source_paths = {
        "fantom_constructor": fantom_constructor_path,
        "opentom_constructor": opentom_constructor_path,
        "draft_annotations": draft_annotations_path,
        "review_registry": review_registry_path,
    }
    for role, path in source_paths.items():
        if not path.is_file():
            raise NaturalRendererError(f"missing source artifact:{role}:{path}")
    source_records = {
        role: _source_record(path, source_root) for role, path in source_paths.items()
    }
    fixture = not all(
        _production_source_match(contract, role, path, source_root)
        for role, path in source_paths.items()
    )
    fantom = pd.read_csv(fantom_constructor_path)
    opentom = pd.read_csv(opentom_constructor_path)
    drafts = pd.read_csv(draft_annotations_path)
    registry = pd.read_csv(review_registry_path)
    included, excluded = _eligible_items(fantom, opentom, drafts, registry, contract)
    split_assignment = _assign_splits(included, contract)
    template_by_split = contract["split_contract"]["template_family_by_split"]

    world_keys: list[dict[str, Any]] = []
    candidate_keys: list[dict[str, Any]] = []
    action_keys: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    rendered: list[dict[str, Any]] = []
    split_items: dict[str, list[dict[str, Any]]] = {
        split: sorted(
            [item for item in included if split_assignment[item["construction_id"]] == split],
            key=lambda item: item["construction_id"],
        )
        for split in SPLITS
    }
    for split in SPLITS:
        for split_index, item in enumerate(split_items[split]):
            template_family = template_by_split[split]
            order_rotation = split_index % 4
            label_rotation = (2 * split_index) % 4
            world_payload = {
                "schema_version": "acl2027_e3_f_world_key_v1",
                "construction_id": item["construction_id"],
                "dataset_id": item["dataset_id"],
                "world_id": f"OpenToM::{item['story_id']}",
                "cluster_id": item["cluster_id"],
                "target_agent": item["target_agent"],
                "mover": item["mover"],
                "entity_of_interest": item["entity_of_interest"],
                "context": item["context"],
                "endpoint_verifiability_basis": item["endpoint_verifiability_basis"],
                "source_constructor_row_sha256": item[
                    "source_constructor_row_sha256"
                ],
                "mapping_status": "human_pending",
                "human_gold_verified": False,
            }
            world_hash = canonical_sha256(world_payload)
            world_key = dict(world_payload, world_semantics_sha256=world_hash)
            candidate_payload = {
                "schema_version": "acl2027_e3_f_candidate_key_v1",
                "construction_id": item["construction_id"],
                "world_semantics_sha256": world_hash,
                "candidates": item["candidates"],
                "source_draft_row_sha256": item["source_draft_row_sha256"],
                "candidate_validation_status": "human_pending",
                "genuine_human_annotation": False,
            }
            candidate_hash = canonical_sha256(candidate_payload)
            candidate_key = dict(candidate_payload, candidate_key_sha256=candidate_hash)
            query = contract["renderer"]["action_query_templates"][
                template_family
            ].format(
                target_agent=item["target_agent"],
                entity_of_interest=item["entity_of_interest"],
            )
            action_payload = {
                "schema_version": "acl2027_e3_f_action_key_v1",
                "construction_id": item["construction_id"],
                "world_semantics_sha256": world_hash,
                "candidate_key_sha256": candidate_hash,
                "endpoint_id": f"search_first::{item['construction_id']}",
                "endpoint_type": "belief_conditioned_search_first_location",
                "action_query": query,
                "action_options": [
                    {
                        "candidate_id": candidate["candidate_id"],
                        "action_text": candidate["text"],
                    }
                    for candidate in item["candidates"]
                ],
                "gold_action_candidate_id": None,
                "action_gold": None,
                "mapping_status": "human_pending",
                "human_gold_verified": False,
            }
            action_hash = canonical_sha256(action_payload)
            action_key = dict(action_payload, action_key_sha256=action_hash)
            arm_rows = render_item_arms(
                item,
                split,
                template_family,
                order_rotation,
                label_rotation,
                contract,
                world_hash,
                candidate_hash,
                action_hash,
            )
            manifest = {
                "schema_version": "acl2027_e3_split_manifest_row_v1",
                "construction_id": item["construction_id"],
                "dataset_id": item["dataset_id"],
                "world_id": world_key["world_id"],
                "endpoint_id": action_key["endpoint_id"],
                "split": split,
                "template_family": template_family,
                "lexicon_family": _normalize_family(item["entity_of_interest"]),
                "world_semantics_sha256": world_hash,
                "candidate_key_sha256": candidate_hash,
                "action_key_sha256": action_hash,
                "candidate_order_rotation": order_rotation,
                "label_rotation": label_rotation,
                "displayed_options": arm_rows[0]["displayed_options"],
                "mapping_status": "human_pending",
                "human_gold_verified": False,
                "human_validation_gate_pass": False,
                "scoring_authorized": False,
                "claim_eligible": False,
            }
            world_keys.append(world_key)
            candidate_keys.append(candidate_key)
            action_keys.append(action_key)
            manifests.append(manifest)
            rendered.extend(arm_rows)

    split_audit = _split_audit(manifests)
    balance_audit = _balance_audit(manifests)
    if not split_audit["joint_disjoint_pass"]:
        raise NaturalRendererError("internal split assignment failed disjointness")
    if not (
        balance_audit["cyclic_order_balance_pass"]
        and balance_audit["cyclic_label_balance_pass"]
    ):
        raise NaturalRendererError("internal cyclic order/label balance failed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_rows = {
        "world_key.jsonl": world_keys,
        "candidate_key.jsonl": candidate_keys,
        "action_key.jsonl": action_keys,
        "e3_split_manifest.jsonl": manifests,
        "rendered_four_arm_prompts.jsonl": rendered,
        "excluded_items.jsonl": excluded,
    }
    for filename, rows in output_rows.items():
        write_jsonl(output_dir / filename, rows)
    output_hashes = {
        filename: sha256(output_dir / filename) for filename in output_rows
    }
    decision = {
        "schema_version": "acl2027_e3_f_natural_renderer_build_v1",
        "artifact_type": "acl2027_e3_f_natural_four_arm_pending_package",
        "evidence_class": "human_pending_renderer_infrastructure",
        "contract_path": _relative_or_absolute(contract_path, source_root),
        "contract_sha256": sha256(contract_path),
        "fixture": fixture,
        "source_artifacts": source_records,
        "production_source_anchors_match": not fixture,
        "renderer_id": contract["renderer"]["renderer_id"],
        "renderer_version": contract["renderer"]["renderer_version"],
        "renderer_sha256": canonical_sha256(contract["renderer"]),
        "included_item_count": len(included),
        "excluded_item_count": len(excluded),
        "rendered_arm_count": len(rendered),
        "split_counts": Counter(row["split"] for row in manifests),
        "split_audit": split_audit,
        "balance_audit": balance_audit,
        "output_artifact_sha256": output_hashes,
        "mapping_status": "human_pending",
        "human_gold_verified": False,
        "human_validation_gate_pass": False,
        "scoring_authorized": False,
        "claim_eligible": False,
        "allowed_use": "Human review and renderer-integrity audit only.",
        "forbidden_use": "No model scoring, Gate E3/F pass, action-validity claim, or unelicited-belief-use claim.",
    }
    write_json(output_dir / "build_decision.json", decision)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--fantom-constructor", required=True, type=Path)
    parser.add_argument("--opentom-constructor", required=True, type=Path)
    parser.add_argument("--draft-annotations", required=True, type=Path)
    parser.add_argument("--review-registry", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(
        "Rendering a human-pending four-arm package only; no model execution, "
        "scoring, or human-gold substitution is performed."
    )
    decision = build_natural_four_arm_package(
        contract_path=args.contract,
        fantom_constructor_path=args.fantom_constructor,
        opentom_constructor_path=args.opentom_constructor,
        draft_annotations_path=args.draft_annotations,
        review_registry_path=args.review_registry,
        output_dir=args.output_dir,
        source_root=args.source_root,
    )
    print(json.dumps(decision, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
