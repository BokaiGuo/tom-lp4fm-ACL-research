#!/usr/bin/env python3
"""Interpret the matched Qwen2.5 Base/Instruct saturation contrast."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruct-audit", required=True)
    parser.add_argument("--base-audit", required=True)
    parser.add_argument("--qwen3-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    instruct, base, qwen3 = map(load, (args.instruct_audit, args.base_audit, args.qwen3_audit))
    base_gates = base["gates"]
    base_full = all(bool(value) for value in base_gates.values())
    base_directional = bool(base_gates["pooled_subadditivity"] and base_gates["both_predicates_replicate"])
    base_controls = sum(bool(base_gates[name]) for name in ("weakest_link_beats_additive", "average_saturation_beats_additive"))
    if base_full:
        decision = "qwen25_family_saturation_with_qwen3_generation_boundary"
        allowed = "Claim the directional law across the tested Qwen2.5 Base/Instruct pair, with Qwen3 as a generation-sensitive boundary."
    elif base_directional:
        decision = "qwen25_directional_law_without_full_control_replication"
        allowed = "Claim a Qwen2.5-family directional residual, while retaining predictor-control uncertainty."
    elif base_controls:
        decision = "instruction_tuning_associated_amplitude_and_direction_shift"
        allowed = "Claim that the strong directional law is associated with the Instruct checkpoint; Base preserves only partial control-relative shape."
    else:
        decision = "instruct_checkpoint_specific_directional_saturation"
        allowed = "Scope the directional saturation law to Qwen2.5-7B-Instruct; Base and Qwen3 define matched specificity boundaries."
    result = {
        "decision": decision,
        "instruct_gates": instruct["gates"],
        "base_gates": base_gates,
        "qwen3_gates": qwen3["gates"],
        "base_full_gate": base_full,
        "base_directional_gate": base_directional,
        "base_control_gate_count": base_controls,
        "allowed_now": allowed,
        "forbidden_now": "Do not call checkpoint association a causal training mechanism or claim broad model-family transfer.",
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
