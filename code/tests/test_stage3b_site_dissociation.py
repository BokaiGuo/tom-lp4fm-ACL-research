from __future__ import annotations

import argparse

from scripts.analyze_stage3b_site_dissociation import decide, summarize


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        min_story_vs_random_delta=0.2,
        min_story_vs_description_delta=0.05,
        min_story_recovery=0.05,
        min_final_delta=1.0,
        min_final_recovery=0.5,
        min_final_vs_story_delta=0.5,
    )


def test_final_token_recovery_does_not_promote_binding_mechanism() -> None:
    rows = [
        {
            "surface": "query_binding",
            "mean_patch_delta_vs_corrupt": "0.02",
            "mean_recovery_fraction": "0.01",
        },
        {
            "surface": "description_last",
            "mean_patch_delta_vs_corrupt": "0.00",
            "mean_recovery_fraction": "0.00",
        },
        {
            "surface": "random_token",
            "mean_patch_delta_vs_corrupt": "0.01",
            "mean_recovery_fraction": "0.00",
        },
        {
            "surface": "final_token",
            "mean_patch_delta_vs_corrupt": "4.00",
            "mean_recovery_fraction": "0.90",
        },
    ]

    payload = decide(summarize(rows), _args())

    assert payload["decision"] == "late_output_policy_candidate"


def test_story_query_selectivity_promotes_binding_candidate() -> None:
    rows = [
        {
            "surface": "query_binding",
            "mean_patch_delta_vs_corrupt": "0.40",
            "mean_recovery_fraction": "0.08",
        },
        {
            "surface": "description_last",
            "mean_patch_delta_vs_corrupt": "0.10",
            "mean_recovery_fraction": "0.01",
        },
        {
            "surface": "random_token",
            "mean_patch_delta_vs_corrupt": "0.05",
            "mean_recovery_fraction": "0.00",
        },
    ]

    payload = decide(summarize(rows), _args())

    assert payload["decision"] == "story_query_binding_candidate"
