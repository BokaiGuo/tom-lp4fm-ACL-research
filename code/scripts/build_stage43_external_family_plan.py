#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from typing import Any

from build_stage40_typed_response_operator_plan import HELMERT_AXES


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(paths: list[str]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stimuli-jsonls", nargs="+", required=True)
    parser.add_argument("--base-to-instruct-covectors", required=True)
    parser.add_argument("--instruct-to-base-covectors", required=True)
    parser.add_argument("--stage41-pairs", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args(); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    directions = {
        "base_basis_to_instruct": (args.base_to_instruct_covectors, "Qwen/Qwen2.5-7B-Instruct"),
        "instruct_basis_to_base": (args.instruct_to_base_covectors, "Qwen/Qwen2.5-7B"),
    }
    strata = [(1024, -2), (2048, -2), (2048, -1)]
    norms = {}
    for direction, (path, _) in directions.items():
        rows = [r for r in read_csv(path) if r["covector_role"] == "target" and r["residual_space"] == "applied_typed_projection"]
        for length, layer in strata:
            values = [float(r["native_applied_norm"]) for r in rows if f"__{length}__" in r["candidate_cell_id"] and int(r["layer"]) == layer]
            norms[(direction, length, layer)] = median(values)
    pairs = read_csv(args.stage41_pairs)
    gammas = {}
    for length, layer in strata:
        values = [float(r["instruct_over_base_gain"]) for r in pairs if f"__{length}__" in r["candidate_cell_id"] and int(r["layer"]) == layer]
        gammas[(length, layer)] = median(values)
    stimuli = [r for r in read_jsonl(args.stimuli_jsonls) if r["info_level"] == "L3-mis-other-agent" and r["context_target_tokens"] in {1024, 2048}]
    axes: dict[str, Any] = {**HELMERT_AXES, "random_norm_matched": "stable_seeded_random"}
    plan = []
    for direction, (_, model) in directions.items():
        for stimulus in stimuli:
            length = int(stimulus["context_target_tokens"])
            for _, layer in [s for s in strata if s[0] == length]:
                family = stimulus["pressure_type"]
                cell = f"{family}__{length}__L3-mis-other-agent"
                for axis_name, coefficients in axes.items():
                    for dose in (-0.5, -0.25, 0.25, 0.5):
                        plan.append({
                            "execution_id": f"{direction}__{cell}__{layer}__{stimulus['item_id']}__{axis_name}__dose_{dose:+.2f}",
                            "transport_direction": direction, "candidate_cell_id": cell, "layer": layer,
                            "item_id": stimulus["item_id"], "target_stimulus_id": stimulus["stimulus_id"],
                            "target_channel": "other_agent", "target_model": model,
                            "activation_site": "decoder_layer_final_token_output", "axis_name": axis_name,
                            "axis_role": "simplex_basis" if axis_name.startswith("helmert") else "random_control",
                            "candidate_order": "queried_belief,reality,other_agent,object_distractor",
                            "axis_coefficients_json": json.dumps(coefficients),
                            "dose_fraction_of_native_applied_norm": dose,
                            "frozen_native_applied_norm": norms[(direction, length, layer)],
                            "frozen_gamma": gammas[(length, layer)], "frozen_source_stratum": f"role_object_decoy__{length}__L3-mis-other-agent__layer_{layer}",
                            "external_family": family, "response_vector": "centered_typed_logit_change_K_minus_1",
                            "evidence_tier": "pre_registered_external_family_frozen_calibration",
                        })
    write_csv(out / "stage43_external_family_plan.csv", plan)
    decision = {"decision": "stage43_external_family_frozen_protocol_ready", "n_plan_rows": len(plan), "n_groups": len(plan)//16, "families": sorted(set(r["external_family"] for r in plan)), "calibration": "frozen_from_stage39_stage41_no_external_refit"}
    (out / "stage43_external_family_decision.json").write_text(json.dumps(decision, indent=2)+"\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__": main()
