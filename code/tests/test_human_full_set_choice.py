from __future__ import annotations

from scripts.audit_human_full_set_choices import annotate_responses, dataset_report
from scripts.build_human_full_set_choice_pack import build_sheets, sample_items


def _candidates(dataset: str, n: int) -> list[dict[str, str]]:
    return [
        {
            "item_id": f"{dataset}-{index}", "dataset": dataset,
            "cluster_id": f"{dataset}-c{index}", "context": "story", "question": "where?",
            "queried_belief": f"belief {index}", "reality": f"reality {index}",
            "other_source": f"source {index}", "generic_plausible": f"generic {index}",
        }
        for index in range(n)
    ]


def test_choice_pack_samples_one_hundred_clusters_per_dataset_and_hides_roles() -> None:
    selected = sample_items(_candidates("FANToM-v1", 105) + _candidates("OpenToM", 103), 100, 7)
    sheets, hidden = build_sheets(selected, ("A", "B", "C"), 7)
    assert len(selected) == 200
    assert all(len(rows) == 200 for rows in sheets.values())
    assert len(hidden) == 600
    assert not any("role" in key for key in sheets["A"][0])


def test_human_ceiling_audit_recovers_stable_target_choices() -> None:
    selected = _candidates("OpenToM", 100)
    sheets, hidden = build_sheets(selected, ("A", "B", "C"), 7)
    key = {(row["respondent_id"], row["dataset"], row["item_id"]): row for row in hidden}
    for respondent, rows in sheets.items():
        for row in rows:
            hidden_row = key[(respondent, row["dataset"], row["item_id"])]
            belief_label = next(label for label in "ABCD" if hidden_row[f"candidate_{label}_role"] == "queried_belief")
            row["selected_candidate_A_B_C_D_or_abstain"] = belief_label
            row["question_well_formed_1to5"] = "5"
    records = annotate_responses(list(sheets.values()), hidden)
    report = dataset_report(records, seed=1, resamples=100)
    assert report["human_full_set_ceiling_pass"]
    assert report["choice_rates"]["queried_belief"]["estimate"] == 1.0
