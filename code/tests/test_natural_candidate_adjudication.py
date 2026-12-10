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
