#!/usr/bin/env python3
"""Build the frozen cross-model verdict for the generic-distractor control."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_analysis(path: Path, expected_model: str) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("n_rows") != 2880 or report.get("n_worlds") != 120:
        raise ValueError(f"{expected_model}: analysis is incomplete")
    if report.get("model") != expected_model:
        raise ValueError(f"expected {expected_model}, found {report.get('model')}")
    return {
        "model": expected_model,
        "analysis": str(path),
        "analysis_sha256": sha256(path),
        "evidence_tier": report["evidence_tier"],
        "primary": report["metrics"]["other_agent_minus_generic_focal_winner"],
        "secondary_object": report["metrics"]["other_agent_minus_object_focal_winner"],
        "gate_checks": report["gate_checks"],
        "source_specific_gate_pass": report["source_specific_gate_pass"],
        "strata": report["strata"],
        "leave_one_world_out": report["leave_one_world_out"],
    }


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def interval(item: dict[str, Any]) -> str:
    return f"{pct(float(item['estimate']))} [{pct(float(item['ci_low']))}, {pct(float(item['ci_high']))}]"


def cross_model_decision(passes: list[bool]) -> tuple[str, bool]:
    cross_model_pass = bool(passes) and all(passes)
    if cross_model_pass:
        return "portable_source_specific_capture_supported", True
    if any(passes):
        return "source_specific_capture_model_conditional", False
    return "general_pairwise_top1_blind_spot_only", False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-analysis", required=True)
    parser.add_argument("--llama-analysis", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    models = [
        load_analysis(Path(args.qwen_analysis), "Qwen2.5-7B-Instruct (8-bit)"),
        load_analysis(Path(args.llama_analysis), "Llama-3.2-3B-Instruct (float16)"),
    ]
    decision, cross_model_pass = cross_model_decision(
        [bool(model["source_specific_gate_pass"]) for model in models]
    )
    report = {
        "decision": decision,
        "complete": True,
        "models": models,
        "cross_model_source_specific_gate_pass": cross_model_pass,
        "expansion_allowed_by_frozen_sequence": cross_model_pass,
        "failure_action_applied": not cross_model_pass,
        "allowed_now": (
            "Promote source-specific excess capture for these two named checkpoints."
            if cross_model_pass
            else "Retain the general pairwise-versus-top-1 evaluation blind spot; report any "
            "single-model source contrast only as model-conditional."
        ),
        "forbidden_now": (
            "Do not add checkpoints to rescue portability after a failed frozen gate; do not "
            "claim internal source representations, causal routing, human-like ToM, or a "
            "universal model-family law."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rows = [
        "| {model} | {tier} | {primary} | {object} | {gate} |".format(
            model=model["model"],
            tier=model["evidence_tier"],
            primary=interval(model["primary"]),
            object=interval(model["secondary_object"]),
            gate=str(model["source_specific_gate_pass"]).lower(),
        )
        for model in models
    ]
    markdown = f"""# Prospective generic-distractor cross-model verdict

Date: 2026-10-08  
Decision: `{decision}`

| Model | Evidence | Other-agent - generic focal capture | Other-agent - object focal capture | Frozen gate |
|---|---|---:|---:|---:|
{chr(10).join(rows)}

The independent unit is the world. Intervals are 20,000-resample percentile
bootstrap intervals over worlds, carrying all conditions, rotations, and
surfaces together. The frozen gate additionally requires positive effects in
both surfaces, all three template families, all four candidate sets, and every
leave-one-world-out estimate.

Cross-model source-specific gate: `{str(cross_model_pass).lower()}`.

If false, the scientific conclusion is the general pairwise-versus-top-1
evaluation blind spot. A passing single checkpoint may be reported only as a
model-conditional behavioral result; checkpoint expansion is not used to rescue
portability. No result identifies an internal source representation, causal
routing, human-like theory of mind, or a universal model-family law.

Evidence pointers:

- Qwen analysis: `{args.qwen_analysis}`
- Llama analysis: `{args.llama_analysis}`
- Machine-readable verdict: `{args.output}`
- Frozen protocol: `docs/research/coling2027_generic_distractor_protocol.md`
"""
    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown, encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
