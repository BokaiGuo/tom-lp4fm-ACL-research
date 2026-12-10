from __future__ import annotations

from scripts.audit_natural_rewrite_annotations import audit, complete
from scripts.build_natural_rewrite_validation_pack import build_authoring_rows, build_blind_validation


def candidate_row(index: int) -> dict[str, str]:
    return {
        "item_id": f"i{index}", "dataset": "OpenToM", "cluster_id": str(index),
        "context": "base", "question": "where?", "queried_belief": "box",
        "reality": "drawer", "other_source": "shelf", "generic_plausible": "desk",
    }


def test_authoring_is_cluster_unique_and_blind_pack_hides_cells() -> None:
    authoring = build_authoring_rows([candidate_row(1), candidate_row(2)], seed=1, target_clusters=2)
    for row in authoring:
        for cell in ("belief_first_explicit", "belief_first_pronoun", "event_first_explicit", "event_first_pronoun"):
            row[f"{cell}_context"] = cell
        row["world_state_inventory"] = "same"
        row["proposition_inventory"] = "same"
        row["queried_agent_unchanged_yes_no"] = "yes"
        row["candidate_strings_unchanged_yes_no"] = "yes"
    public, hidden = build_blind_validation(authoring, seed=2)
    assert len(public) == len(hidden) == 2
    assert not any("belief_first" in key for key in public[0])
    assert {hidden[0][f"version_{label}_cell"] for label in "ABCD"} == {
        "belief_first_explicit", "belief_first_pronoun", "event_first_explicit", "event_first_pronoun"
    }


def test_two_complete_matching_validators_pass() -> None:
    row = {"item_id": "i1", "exclude_item_0_1": "0"}
    for label in "ABCD":
        for judgment in ("same_world_state_yes_no_uncertain", "same_queried_belief_yes_no_uncertain", "same_candidate_licensing_yes_no_uncertain"):
            row[f"version_{label}_{judgment}"] = "yes"
        row[f"version_{label}_semantic_validity_1to5"] = "5"
    assert complete([row])
    result = audit([row], [dict(row)])
    assert result["model_scoring_authorized"]
