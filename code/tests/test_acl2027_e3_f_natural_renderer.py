from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.build_acl2027_e3_f_natural_renderer import (
    CONTRACT_SCHEMA,
    build_natural_four_arm_package,
    sha256_text,
    validate_contract,
)
from scripts.validate_acl2027_e3_f_natural_renderer import (
    validate_natural_four_arm_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = (
    REPO_ROOT / "acl2027_workspace/e3_f_natural_renderer_contract_20261120.json"
)
ARMS = {
    "action_only",
    "belief_report_same_context",
    "belief_report_separate_context",
    "neutral_report_same_context",
}


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _source_assets(root: Path, *, open_count: int = 12) -> dict[str, Path]:
    opentom_rows: list[dict[str, object]] = []
    fantom_rows: list[dict[str, object]] = []
    draft_rows: list[dict[str, object]] = []
    registry_rows: list[dict[str, object]] = []
    for index in range(open_count):
        construction_id = f"OTM-CAND-{index + 1:03d}"
        entity = f"object_{index}"
        original = f"place_{index}_old"
        reality = f"place_{index}_new"
        opentom_rows.append(
            {
                "construction_id": construction_id,
                "dataset": "OpenToM",
                "cluster_id": f"story-{index}",
                "set_id": f"story-{index}",
                "story_id": f"story-{index}",
                "target_agent": f"Observer{index}",
                "mover": f"Mover{index}",
                "entity_of_interest": entity,
                "context": (
                    f"Observer{index} saw the {entity} in {original}. "
                    f"Observer{index} then left. Mover{index} moved the {entity} "
                    f"to {reality}."
                ),
                "original_plot_trace": "observer leaves before move",
                "original_question": f"Where does Observer{index} think the {entity} is?",
                "queried_belief_candidate_official": original,
                "reality_candidate": reality,
                "official_narrator_final_question": f"Where is the {entity}?",
                "official_mover_final_answer": reality,
                "official_original_place": original,
                "official_metadata_new_location": reality,
                "narrator_metadata_reality_exact_match_yes_no": "yes",
                "reality_evidence_quote": f"moved to {reality}",
            }
        )
        draft_rows.append(
            {
                "construction_id": construction_id,
                "dataset": "OpenToM",
                "cluster_id": f"story-{index}",
                "annotator": "agent-draft-a2",
                "eligibility_yes_no_uncertain": "yes",
                "queried_belief_candidate": original,
                "queried_belief_provenance": "official observer belief",
                "reality_candidate": reality,
                "reality_provenance": "official narrator reality",
                "other_source_candidate": f"place_{index}_source",
                "other_source_provenance": "proposed fallible location card",
                "generic_plausible_candidate": f"place_{index}_generic",
                "generic_candidate_rationale": "proposed unsourced location distractor",
                "genuine_human_annotation": False,
                "gate_eligible": False,
                "model_scoring_authorized": False,
            }
        )
        registry_rows.append(
            {
                "construction_id": construction_id,
                "dataset": "OpenToM",
                "cluster_id": f"story-{index}",
                "n_agent_drafts": 1,
                "human_final_label": "",
                "human_review_status": "pending",
                "genuine_human_annotation": False,
                "gate_eligible": False,
                "model_scoring_authorized": False,
            }
        )

    fantom_rows.append(
        {
            "construction_id": "FAN-CAND-001",
            "dataset": "FANToM-v1",
            "cluster_id": "conversation-1",
            "set_id": "conversation-1",
            "part_id": "part-1",
            "target_agent": "Speaker",
            "context": "A conversation about a preference, without a frozen action endpoint.",
            "original_question": "What does Speaker believe?",
            "queried_belief_candidate_official": "unknown",
        }
    )
    draft_rows.append(
        {
            "construction_id": "FAN-CAND-001",
            "dataset": "FANToM-v1",
            "cluster_id": "conversation-1",
            "annotator": "agent-draft-a2",
            "eligibility_yes_no_uncertain": "yes",
            "queried_belief_candidate": "answer a",
            "queried_belief_provenance": "draft",
            "reality_candidate": "answer b",
            "reality_provenance": "draft",
            "other_source_candidate": "answer c",
            "other_source_provenance": "draft",
            "generic_plausible_candidate": "answer d",
            "generic_candidate_rationale": "draft",
            "genuine_human_annotation": False,
            "gate_eligible": False,
            "model_scoring_authorized": False,
        }
    )
    registry_rows.append(
        {
            "construction_id": "FAN-CAND-001",
            "dataset": "FANToM-v1",
            "cluster_id": "conversation-1",
            "n_agent_drafts": 1,
            "human_final_label": "",
            "human_review_status": "pending",
            "genuine_human_annotation": False,
            "gate_eligible": False,
            "model_scoring_authorized": False,
        }
    )

    paths = {
        "fantom": root / "fantom.csv",
        "opentom": root / "opentom.csv",
        "drafts": root / "drafts.csv",
        "registry": root / "registry.csv",
    }
    pd.DataFrame(fantom_rows).to_csv(paths["fantom"], index=False)
    pd.DataFrame(opentom_rows).to_csv(paths["opentom"], index=False)
    pd.DataFrame(draft_rows).to_csv(paths["drafts"], index=False)
    pd.DataFrame(registry_rows).to_csv(paths["registry"], index=False)
    return paths


def _build(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    sources = _source_assets(tmp_path)
    output = tmp_path / "package"
    decision = build_natural_four_arm_package(
        contract_path=CONTRACT_PATH,
        fantom_constructor_path=sources["fantom"],
        opentom_constructor_path=sources["opentom"],
        draft_annotations_path=sources["drafts"],
        review_registry_path=sources["registry"],
        output_dir=output,
        source_root=tmp_path,
    )
    return output, decision


def _rewrite_arm(package: Path, item_id: str, arm: str, mutate) -> None:
    path = package / "rendered_four_arm_prompts.jsonl"
    rows = _read_jsonl(path)
    for row in rows:
        if row["construction_id"] == item_id and row["arm"] == arm:
            mutate(row)
            break
    _write_jsonl(path, rows)


def test_checked_in_contract_is_valid_and_fail_closed() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    assert contract["schema_version"] == CONTRACT_SCHEMA
    assert validate_contract(contract) == []
    assert contract["authorization"] == {
        "human_validation_gate_pass": False,
        "scoring_authorized": False,
        "claim_eligible": False,
    }


def test_builder_emits_four_arms_only_for_structured_actionable_items(
    tmp_path: Path,
) -> None:
    package, decision = _build(tmp_path)
    rows = _read_jsonl(package / "rendered_four_arm_prompts.jsonl")
    exclusions = _read_jsonl(package / "excluded_items.jsonl")

    assert len(rows) == 12 * 4
    assert {row["dataset_id"] for row in rows} == {"OpenToM"}
    assert {row["arm"] for row in rows} == ARMS
    assert all(row["mapping_status"] == "human_pending" for row in rows)
    assert all(row["human_gold_verified"] is False for row in rows)
    assert all(row["action_gold"] is None for row in rows)
    assert any(row["construction_id"] == "FAN-CAND-001" for row in exclusions)
    assert decision["human_validation_gate_pass"] is False
    assert decision["scoring_authorized"] is False
    assert decision["claim_eligible"] is False


def test_e3_manifest_is_jointly_disjoint_and_cyclically_balanced(
    tmp_path: Path,
) -> None:
    package, decision = _build(tmp_path)
    manifest = _read_jsonl(package / "e3_split_manifest.jsonl")

    assert {row["split"] for row in manifest} == {
        "discovery",
        "validation",
        "locked_test",
    }
    for axis in ("world_id", "template_family", "lexicon_family"):
        split_values = {
            split: {row[axis] for row in manifest if row["split"] == split}
            for split in ("discovery", "validation", "locked_test")
        }
        assert not split_values["discovery"] & split_values["validation"]
        assert not split_values["discovery"] & split_values["locked_test"]
        assert not split_values["validation"] & split_values["locked_test"]
    assert decision["split_audit"]["joint_disjoint_pass"] is True
    assert decision["balance_audit"]["cyclic_order_balance_pass"] is True
    assert decision["balance_audit"]["cyclic_label_balance_pass"] is True


def test_validator_accepts_structure_but_rejects_scoring_without_human_gold(
    tmp_path: Path,
) -> None:
    package, _ = _build(tmp_path)

    report = validate_natural_four_arm_package(CONTRACT_PATH, package, tmp_path)

    assert report["structural_validation_pass"] is True
    assert report["scientific_readiness_pass"] is False
    assert report["package_accepted_for_scoring"] is False
    assert report["claim_eligible"] is False
    assert "genuine_human_action_gold_missing" in report["scientific_blockers"]


def test_validator_rejects_renderer_or_prompt_hash_drift(tmp_path: Path) -> None:
    package, _ = _build(tmp_path)

    def mutate(row: dict[str, object]) -> None:
        row["prompt_text"] = str(row["prompt_text"]) + " DRIFT"
        row["prompt_sha256"] = sha256_text(str(row["prompt_text"]))

    _rewrite_arm(package, "OTM-CAND-001", "action_only", mutate)
    report = validate_natural_four_arm_package(CONTRACT_PATH, package, tmp_path)

    assert report["structural_validation_pass"] is False
    assert any("renderer_output_drift" in error for error in report["structural_errors"])


def test_validator_rejects_candidate_or_world_inconsistency_across_arms(
    tmp_path: Path,
) -> None:
    package, _ = _build(tmp_path)

    def mutate(row: dict[str, object]) -> None:
        row["candidate_key_sha256"] = "f" * 64

    _rewrite_arm(package, "OTM-CAND-002", "belief_report_same_context", mutate)
    report = validate_natural_four_arm_package(CONTRACT_PATH, package, tmp_path)

    assert report["structural_validation_pass"] is False
    assert any("candidate_key" in error for error in report["structural_errors"])


def test_validator_rejects_report_leakage_into_action_only(tmp_path: Path) -> None:
    package, _ = _build(tmp_path)

    def mutate(row: dict[str, object]) -> None:
        row["report_instruction"] = "State the target's belief before acting."
        row["intermediate_report_required"] = True

    _rewrite_arm(package, "OTM-CAND-003", "action_only", mutate)
    report = validate_natural_four_arm_package(CONTRACT_PATH, package, tmp_path)

    assert report["structural_validation_pass"] is False
    assert any("action_only_report_leakage" in error for error in report["structural_errors"])


def test_validator_rejects_unmatched_neutral_control(tmp_path: Path) -> None:
    package, _ = _build(tmp_path)

    def mutate(row: dict[str, object]) -> None:
        row["report_instruction"] = "Copy the header."
        row["report_instruction_token_count"] = 3

    _rewrite_arm(package, "OTM-CAND-004", "neutral_report_same_context", mutate)
    report = validate_natural_four_arm_package(CONTRACT_PATH, package, tmp_path)

    assert report["structural_validation_pass"] is False
    assert any("neutral_control_not_format_order_matched" in error for error in report["structural_errors"])


def test_all_key_hashes_and_arm_invariants_validate_before_human_review(
    tmp_path: Path,
) -> None:
    package, _ = _build(tmp_path)
    report = validate_natural_four_arm_package(CONTRACT_PATH, package, tmp_path)

    assert report["key_hash_audit_pass"] is True
    assert report["four_arm_invariant_pass"] is True
    assert report["split_disjoint_audit_pass"] is True
    assert report["cyclic_balance_audit_pass"] is True
    assert report["human_validation_gate_pass"] is False
    assert report["scoring_authorized"] is False


def test_validator_cli_runs_directly_without_pythonpath(tmp_path: Path) -> None:
    package, _ = _build(tmp_path)
    output = tmp_path / "validation.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/validate_acl2027_e3_f_natural_renderer.py"),
            "--contract",
            str(CONTRACT_PATH),
            "--package-dir",
            str(package),
            "--source-root",
            str(tmp_path),
            "--output",
            str(output),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(output.read_text(encoding="utf-8"))[
        "structural_validation_pass"
    ] is True

