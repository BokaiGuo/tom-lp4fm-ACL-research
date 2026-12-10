#!/usr/bin/env python3
"""Audit whether same-item topology interactions survive story templates."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


AXES = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
}
DIRECTIONS = {"description_order": 1, "coreference_pronoun_ambiguity": -1, "negation_evidential_wording": 1}
TEMPLATES = ("canonical_narrative", "structured_event_log", "passive_voice_report", "compact_indirect_report")


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 8000) -> np.ndarray:
    idx = rng.integers(0, len(values), size=(n, len(values)))
    return values[idx].mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--evaluation-scope",
        choices=("pilot", "full"),
        required=True,
        help="Controls claim-safe decision labels for the pilot or full matrix.",
    )
    args = parser.parse_args()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    with open(args.scores, encoding="utf-8") as handle: rows = list(csv.DictReader(handle))
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows: parents[row["parent_stimulus_id"]].append(row)
    delta = {}
    for group in parents.values():
        base=group[0]
        for axis,(a,b) in AXES.items():
            q={r["linguistic_arm"]:r for r in group if r["linguistic_axis"]==axis}
            delta[(base["crossed_item_id"],base["story_template_family"],int(base["context_target_tokens"]),base["pressure_type"],axis)] = float(q[b]["binding_margin"])-float(q[a]["binding_margin"])
    items=sorted({k[0] for k in delta}); rng=np.random.default_rng(4901); matrix=[]; aggregate_passes=0
    for axis,direction in DIRECTIONS.items():
        item_template={}
        template_sign_passes=0
        for template in TEMPLATES:
            values=[]
            for item in items:
                xs=[]
                for length in (1024,2048):
                    role=delta[(item,template,length,"role_decoy",axis)]; obj=delta[(item,template,length,"object_decoy",axis)]; comp=delta[(item,template,length,"role_object_decoy",axis)]
                    xs.append(comp-.5*(role+obj))
                value=float(np.mean(xs)); values.append(value); item_template[(item,template)]=value
            arr=np.asarray(values); boot=bootstrap(arr,rng); low,high=np.quantile(boot,[.025,.975]); sign_ok=np.sign(arr.mean())==direction; template_sign_passes+=int(sign_ok)
            matrix.append({"linguistic_axis":axis,"template_family":template,"n_items":len(items),"mean_topology_interaction":float(arr.mean()),"ci_low":float(low),"ci_high":float(high),"predicted_direction":direction,"template_sign_pass":int(sign_ok),"template_directional_ci_pass":int(low>0 if direction>0 else high<0)})
        aggregate=np.asarray([np.mean([item_template[(item,t)] for t in TEMPLATES]) for item in items]); boot=bootstrap(aggregate,rng); low,high=np.quantile(boot,[.025,.975]); agg_pass=(low>0 if direction>0 else high<0) and template_sign_passes>=3; aggregate_passes+=int(agg_pass)
        matrix.append({"linguistic_axis":axis,"template_family":"aggregate","n_items":len(items),"mean_topology_interaction":float(aggregate.mean()),"ci_low":float(low),"ci_high":float(high),"predicted_direction":direction,"template_sign_pass":template_sign_passes,"template_directional_ci_pass":int(agg_pass)})
    with open(output/'stage49_template_diversity_matrix.csv','w',newline='',encoding='utf-8') as handle:
        w=csv.DictWriter(handle,fieldnames=list(matrix[0]));w.writeheader();w.writerows(matrix)
    promoted=aggregate_passes==len(AXES)
    scope = args.evaluation_scope
    if scope == "pilot":
        decision_name = (
            "stage49_template_diverse_topology_pilot_promoted"
            if promoted
            else "stage49_template_diverse_topology_pilot_not_promoted"
        )
        allowed = (
            "Advance the prebuilt 30-item full multitemplate matrix."
            if promoted
            else "Localize template-sensitive axes before any full expansion."
        )
        forbidden = "Pilot diversity does not establish broad natural-language or model-family generality."
    else:
        decision_name = (
            "stage49_full_cross_realization_topology_validated"
            if promoted
            else "stage49_full_cross_realization_topology_not_validated"
        )
        allowed = (
            "Claim a cross-realization direction-stable conflict-topology kernel with construction-sensitive gain for the audited model and stimulus design."
            if promoted
            else "Retain the same-item topology result and localize item-by-construction failures."
        )
        forbidden = "The controlled four-template matrix does not establish unrestricted natural-language, human-psycholinguistic, or model-family generality."
    decision={"decision":decision_name,"evaluation_scope":scope,"n_score_rows":len(rows),"n_crossed_items":len(items),"aggregate_axes_passed":aggregate_passes,"aggregate_axes_required":len(AXES),"template_families":list(TEMPLATES),"allowed_now":allowed,"forbidden_now":forbidden}
    (output/'stage49_template_diversity_decision.json').write_text(json.dumps(decision,indent=2)+'\n',encoding='utf-8');print(json.dumps(decision,indent=2))


if __name__ == '__main__': main()
