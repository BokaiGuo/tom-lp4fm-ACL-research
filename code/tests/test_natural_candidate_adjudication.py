from __future__ import annotations

from scripts.adjudicate_natural_candidate_annotations import build_pack, finalize


PROVENANCE = "candidate_{}_provenance_queried_belief_reality_other_source_generic_invalid_uncertain"
FINAL = "candidate_{}_final_role_queried_belief_reality_other_source_generic_plausible_exclude"


def _validator(item: str, dataset: str, cluster: str) -> dict[str, str]:
    row = {
        "item_id": item, "dataset": dataset, "cluster_id": cluster,
        "context": "story", "question": "where?",
        "insertion_preserves_original_question_yes_no_uncertain": "yes",
    }
    for label, role in zip("ABCD", ("queried_belief", "reality", "other_source", "generic"), strict=True):
        row[f"candidate_{label}"] = f"value {label}"
        row[PROVENANCE.format(label)] = role
    return row


def test_third_human_adjudication_builds_final_role_key() -> None:
    validators = []
    hidden = []
    for dataset in ("FANToM-v1", "OpenToM"):
        for index in range(150):
            item = f"{dataset}-{index}"
            validators.append(_validator(item, dataset, f"c{index}"))
            hidden.append({"item_id": item, "other_source_provenance": "speaker"})
    pack = build_pack(validators, validators)
    for row in pack:
        row["retain_item_yes_no"] = "yes"
        row["final_insertion_preserves_question_yes_no"] = "yes"
        row["final_exactly_one_queried_belief_yes_no"] = "yes"
        row["final_generic_plausible_not_source_typed_yes_no"] = "yes"
        row["final_source_generic_matched_yes_no"] = "yes"
        for label, role in zip("ABCD", ("queried_belief", "reality", "other_source", "generic_plausible"), strict=True):
            row[FINAL.format(label)] = role
    candidates, decision = finalize(pack, hidden)
    assert decision["model_scoring_authorized"]
    assert len(candidates) == 300
    assert candidates[0]["queried_belief"] == "value A"
    assert candidates[0]["generic_plausible"] == "value D"


def test_audit_and_adjudication_bind_frozen_inputs(tmp_path, monkeypatch):
    import json
    import sys

    import pytest

    from scripts import adjudicate_natural_candidate_annotations as adjudicate
    from scripts import audit_natural_candidate_annotations as audit
    from scripts import build_natural_candidate_scoring_manifest as scoring

    def invoke(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        module.main()

    sheet = _validator("item", "FANToM-v1", "cluster")
    for field in (
        "exactly_one_queried_belief_answer_yes_no_uncertain",
        "generic_is_plausible_but_not_source_typed_yes_no_uncertain",
        "source_generic_length_frequency_mention_matched_yes_no_uncertain",
    ):
        sheet[field] = "yes"
    sheet["exclude_item_0_1"] = "0"
    for label in "ABCD":
        sheet[f"candidate_{label}_semantic_plausibility_1to5"] = "4"
        sheet[f"candidate_{label}_answer_form_compatible_yes_no_uncertain"] = "yes"
    template, left, right, key, pack, gate = (
        tmp_path / name for name in ("template", "left", "right", "key", "pack", "gate")
    )
    adjudicate.write_csv(template, [{field: sheet[field] for field in audit.STIMULUS_FIELDS}])
    adjudicate.write_csv(left, [sheet])
    adjudicate.write_csv(right, [dict(sheet, candidate_B="different candidate")])
    adjudicate.write_csv(key, [dict(item_id="item", **{
        f"candidate_{label}_role": role
        for label, role in zip("ABCD", adjudicate.ROLES, strict=True)
    })])
    pack.write_text(json.dumps(dict(
        decision="natural_candidate_blinded_validation_pack_ready",
        validation_template_sha256=audit.sha256(template),
        hidden_key_sha256=audit.sha256(key),
    )))
    audit_args = ("--annotations", left, right, "--template", template,
                  "--validation-pack-decision", pack, "--hidden-key", key, "--output", gate)
    with pytest.raises(ValueError, match="Stimulus fields differ"):
        invoke(audit, *audit_args)
    adjudicate.write_csv(right, [dict(sheet, candidate_A_semantic_plausibility_1to5="inf")])
    with pytest.raises(ValueError, match="plausibility"):
        invoke(audit, *audit_args)
    adjudicate.write_csv(right, [sheet])
    invoke(audit, *audit_args)
    assert scoring.human_gate_passed(gate)
    output = tmp_path / "out"
    adjudication_args = ("--validator", left, "--validator", right, "--hidden-key", key,
                         "--human-gate", gate, "--output-dir", output)
    invoke(adjudicate, *adjudication_args)
    completed = output / "third_human_adjudication.csv"
    changed = adjudicate.read_csv(completed)
    changed[0]["candidate_C"] = "substitution"
    adjudicate.write_csv(completed, changed)
    with pytest.raises(ValueError, match="Stimulus fields differ"):
        invoke(adjudicate, *adjudication_args, "--completed-adjudication", completed)
    adjudicate.write_csv(right, [dict(sheet, comment="post-audit change")])
    with pytest.raises(ValueError, match="Validator sheets differ"):
        invoke(adjudicate, *adjudication_args)
    decision = json.loads(gate.read_text())
    decision["gates"] = {}
    gate.write_text(json.dumps(decision))
    assert not scoring.human_gate_passed(gate)
    with pytest.raises(PermissionError, match="has not passed"):
        invoke(adjudicate, *adjudication_args)
