from __future__ import annotations

import json

from scripts.analyze_natural_rewrite_factorial import cluster_effects


def test_cluster_effects_recover_additive_rewrites() -> None:
    rows = []
    for cluster in ("c1", "c2"):
        for order in ("belief_first", "event_first"):
            for reference in ("explicit_name", "controlled_pronoun"):
                v = (1 if order == "event_first" else 0) - (0.5 if reference == "controlled_pronoun" else 0)
                scores = {"queried_belief": 0.0, "reality": v, "other_source": v - 1, "generic_plausible": v - 2}
                rows.append({
                    "cluster_id": cluster, "description_order": order, "reference_form": reference,
                    "primary_sequence_logprobs_json": json.dumps(scores),
                })
    effects = cluster_effects(rows)
    assert effects["c1"]["event_first_minus_belief_first"] == 1.0
    assert effects["c1"]["controlled_pronoun_minus_explicit_name"] == -0.5
    assert effects["c1"]["composition_rho"] == 0.0
    assert effects["c1"]["rewrite_instability_R"] == 1.5
