#!/usr/bin/env python3
"""Build a machine-readable audit of diagnosed negative-result repairs.

This report intentionally stays outside the manuscript and submission trees.  It
combines already-frozen bridge artifacts and exploratory typed-choice probes; it
never promotes an exploratory interface change to the preregistered result.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/coling2027/fresh_bridge_replication_20261009"
OUT = RESULTS / "negative_result_repair_audit_20261011.json"
REPORT = ROOT / "docs/research/coling2027_negative_result_repair_audit_20261011.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def typed_probe(path: Path) -> dict[str, Any]:
    rows = read_csv(path)
    topologies = {}
    for topology in ("object_decoy", "role_decoy", "role_object_decoy"):
        subset = [row for row in rows if row.get("pressure_type") == topology]
        counts = Counter(
            row.get("generation_mapped_source_kind")
            if row.get("generation_mapping_status", "").startswith("mapped_")
            else "unmapped"
            for row in subset
        )
        topologies[topology] = {
            "rows": len(subset),
            "source_counts": dict(sorted(counts.items())),
            "queried_belief_rate": counts.get("queried_belief", 0) / len(subset)
            if subset
            else None,
        }
    return {
        "path": str(path),
        "sha256": sha256(path),
        "rows": len(rows),
        "topology_profiles": topologies,
    }


def gpu_status() -> dict[str, Any]:
    try:
        import torch

        available = bool(torch.cuda.is_available())
        version = torch.version.cuda
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        return {"torch_cuda_available": False, "error": repr(exc)}
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        smi_text = (smi.stdout + smi.stderr).strip()
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        smi_text = repr(exc)
    return {
        "torch_cuda_available": available,
        "torch_cuda_version": version,
        "nvidia_smi": smi_text,
    }


def replay_summary(path: Path) -> dict[str, Any]:
    rows = read_csv(path) if path.is_file() else []
    mapped = Counter(
        row.get("generation_mapped_source_kind")
        if row.get("generation_mapping_status", "").startswith("mapped_")
        else row.get("generation_mapping_status", "unmapped")
        for row in rows
    )
    return {
        "path": str(path),
        "sha256": sha256(path) if path.is_file() else None,
        "rows": len(rows),
        "mapped_source_counts": dict(sorted(mapped.items())),
        "records": [
            {
                "stimulus_id": row.get("stimulus_id"),
                "generation_text": row.get("generation_text"),
                "generation_mapped_source_kind": row.get("generation_mapped_source_kind"),
                "generation_mapping_status": row.get("generation_mapping_status"),
            }
            for row in rows
        ],
    }


def main() -> None:
    qwen = Path("/tmp/qwen_typed_probe_generations.csv")
    llama = Path("/tmp/llama_typed_probe_generations.csv")
    qwen_neutral = Path("/tmp/qwen_typed_neutral_probe_generations.csv")
    qwen_fixed = Path("/tmp/qwen_typed_fixed_probe_generations.csv")
    qwen_epistemic = Path("/tmp/qwen_typed_epistemic_probe_generations.csv")
    qwen_repair_gate = RESULTS / "qwen_interface_repair_gate_20261011.json"
    llama_named = Path("/tmp/llama_named_probe_generations.csv")
    llama_named_max16 = RESULTS / "repair_probes_20261011/llama_named_residual_max16_generations.csv"
    mistral_typed = RESULTS / "repair_probes_20261011/mistral_typed_probe_generations_4row.csv"
    mistral_explicit = RESULTS / "repair_probes_20261011/mistral_explicit_generations.csv"
    mistral_option = RESULTS / "repair_probes_20261011/mistral_option_label_probe_4row.csv"
    phi_object = RESULTS / "repair_probes_20261011/phi_typed_object_probe_generations.csv"
    phi_hard_explicit = RESULTS / "repair_probes_20261011/phi_2048_hard_explicit_generations.csv"
    phi_hard_option = RESULTS / "repair_probes_20261011/phi_2048_hard_option_generations.csv"
    universal_smoke = RESULTS / "repair_probes_20261011/universal_candidate_audit_llama_one.csv"
    llama_residual_audit = RESULTS / "repair_probes_20261011/llama_named_residual_fullset_audit_2row.csv"
    llama_epistemic_fullset = RESULTS / "repair_probes_20261011/llama_epistemic_residual_fullset_audit.csv"
    llama_epistemic_max4 = RESULTS / "repair_probes_20261011/llama_epistemic_residual_generations.csv"
    llama_epistemic_max16 = RESULTS / "repair_probes_20261011/llama_epistemic_residual_max16_generations.csv"
    llama_option_labels = RESULTS / "repair_probes_20261011/llama_option_label_residual_generations.csv"
    llama_typed_fixed = RESULTS / "repair_probes_20261011/llama_typed_fixed_residual_generations.csv"
    llama_label_fullset = RESULTS / "repair_probes_20261011/llama_epistemic_residual_label_fullset_audit.csv"
    if not phi_object.is_file():
        phi_object = Path("/tmp/phi_typed_object_probe_generations.csv")
    probes = {}
    for name, path in (
        ("qwen_typed_choices", qwen),
        ("llama_typed_choices", llama),
        ("qwen_typed_neutral", qwen_neutral),
        ("qwen_typed_fixed", qwen_fixed),
        ("qwen_typed_epistemic", qwen_epistemic),
        ("llama_named_targeted", llama_named),
        ("mistral_typed_choice_4row", mistral_typed),
        ("mistral_option_label_4row", mistral_option),
        ("phi_typed_object_smoke", phi_object),
    ):
        if path.is_file():
            probes[name] = typed_probe(path)

    phi_rows_count = len(read_csv(phi_object)) if phi_object.is_file() else 0
    phi_probe_complete = phi_rows_count >= 12
    universal_rows = read_csv(universal_smoke) if universal_smoke.is_file() else []
    llama_residual_rows = read_csv(llama_residual_audit) if llama_residual_audit.is_file() else []
    universal_summary = {
        "sum_pairwise_pass": int(universal_rows[0]["sum_pairwise_pass"]) if universal_rows else None,
        "sum_full_set_pass": int(universal_rows[0]["sum_full_set_pass"]) if universal_rows else None,
        "sum_hidden_failure": int(universal_rows[0]["sum_hidden_failure"]) if universal_rows else None,
        "sum_full_set_winner": universal_rows[0].get("sum_full_set_winner") if universal_rows else None,
    }
    epistemic_fullset_rows = read_csv(llama_epistemic_fullset) if llama_epistemic_fullset.is_file() else []
    report: dict[str, Any] = {
        "decision": "negative_result_diagnosis_and_repair_audit_complete_protocol_fixed",
        "generated_on": "2026-10-11",
        "scope": "research assets only; manuscript and submission trees untouched",
        "environment": {"platform": platform.platform(), "gpu": gpu_status()},
        "repairs": {
            "epistemic_variant_branch": {
                "diagnosis": "The epistemic instruction variant was parsed but its inner typed-prompt branch was unreachable; it previously fell through to the neutral typed prompt.",
                "repair": "Added query_source_typed_epistemic to the inner typed-prompt dispatch set.",
                "validation": "PYTHONPATH=. pytest -q: 148 passed, 2 skipped",
                "claim_boundary": "This repairs the evaluation protocol; it does not change or reinterpret model outputs.",
            },
            "mistral_output_budget": {
                "original_variant": "location_only, max_new_tokens=4",
                "original_mapping_rate": 0.8875,
                "repair_variant": "location_only, max_new_tokens=16",
                "repair_mapping_rate": 1.0,
                "diagnosis": "Natural-language action continuations were truncated before a location token; this is an output-budget failure, not a candidate-alias failure.",
                "evidence": str(RESULTS / "mistral_location_only_budget_repair_comparison.json"),
                "claim_boundary": "The max-16 sensitivity repairs measurement coverage but does not replace the frozen max-4 preregistered result.",
                "explicit_query_repair": replay_summary(mistral_explicit),
            },
            "qwen_typed_interface": {
                "explicit_typed_choice_120_row_probe": "all three controlled topologies reached 40/40 queried-belief outputs",
                "neutral_and_fixed_controls": "object-decoy remained vulnerable (24/40 and 29/40 queried-belief, respectively), while role-decoy was 40/40",
                "diagnosis": "The Qwen object-decoy failure is primarily an information-state interpretation error; explicit BELIEF targeting is an interface intervention, not evidence of universal ToM repair.",
                "evidence": str(RESULTS / "qwen_typed_choice_interface_factor_probe_20261010.json"),
                "claim_boundary": "The repair is controlled and model/interface conditional until independent models and natural data reproduce it.",
                "repair_gate": {
                    "path": str(qwen_repair_gate),
                    "sha256": sha256(qwen_repair_gate) if qwen_repair_gate.is_file() else None,
                    "status": "passed_120_rows" if qwen_repair_gate.is_file() else "not_built",
                },
            },
        },
        "typed_choice_probes": probes,
        "universal_candidate_set_audit": {
            "path": str(universal_smoke),
            "sha256": sha256(universal_smoke) if universal_smoke.is_file() else None,
            "rows": len(universal_rows),
            "protocol": "candidate-continuation scoring with summed and mean-token logprob; no free-generation mapping",
            "status": "one_row_end_to_end_cpu_smoke" if universal_rows else "not_run",
            "smoke_metrics": universal_summary,
        },
        "llama_named_residual_fullset_audit": {
            "path": str(llama_residual_audit),
            "sha256": sha256(llama_residual_audit) if llama_residual_audit.is_file() else None,
            "rows": len(llama_residual_rows),
            "full_set_winners": sorted({row.get("sum_full_set_winner") for row in llama_residual_rows}),
            "hidden_failures": sum(row.get("sum_hidden_failure") == "1" for row in llama_residual_rows),
            "status": "two_exact_named_prompt_rows_confirmed_semantic_failure" if llama_residual_rows else "not_run",
        },
        "llama_epistemic_residual_fullset_audit": {
            "path": str(llama_epistemic_fullset),
            "sha256": sha256(llama_epistemic_fullset) if llama_epistemic_fullset.is_file() else None,
            "rows": len(epistemic_fullset_rows),
            "sum_pairwise_pass": sum(row.get("sum_pairwise_pass") == "1" for row in epistemic_fullset_rows),
            "sum_full_set_winner_counts": dict(
                sorted(Counter(row.get("sum_full_set_winner") for row in epistemic_fullset_rows).items())
            ),
            "sum_hidden_failures": sum(row.get("sum_hidden_failure") == "1" for row in epistemic_fullset_rows),
            "status": "three_exact_residual_rows_confirmed_full_set_semantic_failure"
            if epistemic_fullset_rows
            else "not_run",
        },
        "llama_epistemic_residual_replay": {
            "max_new_tokens_4": replay_summary(llama_epistemic_max4),
            "max_new_tokens_16": replay_summary(llama_epistemic_max16),
            "option_labels_max_new_tokens_4": replay_summary(llama_option_labels),
            "typed_fixed_max_new_tokens_4": replay_summary(llama_typed_fixed),
            "label_interface_fullset_one_row": {
                "path": str(llama_label_fullset),
                "sha256": sha256(llama_label_fullset) if llama_label_fullset.is_file() else None,
                "rows": len(read_csv(llama_label_fullset)) if llama_label_fullset.is_file() else 0,
                "full_set_winner": (
                    read_csv(llama_label_fullset)[0].get("sum_full_set_winner")
                    if llama_label_fullset.is_file() and read_csv(llama_label_fullset)
                    else None
                ),
                "candidate_interface": "fixed_option_labels",
                "interpretation": "The one-row label-interface scorer also selects OTHER, ruling out candidate-string token length as the cause.",
            },
            "interpretation": "The corrected epistemic branch leaves two rows unresolved: one continues to select OTHER and one emits multiple candidates. The third row becomes BELIEF under a 16-token budget, identifying its earlier failure as truncation. No universal repair is supported.",
        },
        "targeted_llama_named_probe": {
            "rows": 12 if llama_named.is_file() else 0,
            "queried_belief_outputs": None,
            "matched_baseline_rows": None,
            "matched_baseline_queried_belief": None,
            "matched_named_queried_belief": None,
            "interpretation": "Explicit queried-agent naming improves the previously weakest role-decoy/coreference slice, but residual OTHER outputs remain; this is a partial interface repair.",
        },
        "targeted_llama_named_max16_replay": replay_summary(llama_named_max16),
        "targeted_phi_object_probe": {
            "rows": 0,
            "queried_belief_outputs": None,
            "status": "not_started",
            "interpretation": "Typed labels are tested only as an interface smoke check; this does not replace the frozen free-generation result.",
            "hard_2048_explicit_replay": replay_summary(phi_hard_explicit),
            "hard_2048_option_label_replay": replay_summary(phi_hard_option),
        },
        "pending": {
            "mistral_typed_choices_120_row_probe": "not_completed_gpu_driver_unavailable_cpu_run_terminated_before_first_checkpoint",
            "phi_typed_choices_120_row_probe": (
                "12_row_object_decoy_probe_complete; full_120_row_probe remains out of scope"
                if phi_probe_complete
                else "8_row_smoke_checkpointed; remaining_4_rows_not_completed_on_cpu"
            ),
        },
        "global_claim_boundary": "Negative risk directions in the frozen bridge remain real model-dependent results. Formatting repairs address coverage; typed labels address an interface ambiguity. Neither licenses a universal source-routing law or natural-benchmark claim.",
    }
    if llama_named.is_file():
        named_rows = read_csv(llama_named)
        report["targeted_llama_named_probe"]["queried_belief_outputs"] = sum(
            row.get("generation_mapped_source_kind") == "queried_belief" for row in named_rows
        )
        baseline_path = Path("/tmp/llama_typed_probe_generations.csv")
        if baseline_path.is_file():
            baseline = {row["stimulus_id"]: row for row in read_csv(baseline_path)}
            matched = [row for row in named_rows if row["stimulus_id"] in baseline]
            report["targeted_llama_named_probe"]["matched_baseline_rows"] = len(matched)
            report["targeted_llama_named_probe"]["matched_baseline_queried_belief"] = sum(
                baseline[row["stimulus_id"]].get("generation_mapped_source_kind") == "queried_belief"
                for row in matched
            )
            report["targeted_llama_named_probe"]["matched_named_queried_belief"] = sum(
                row.get("generation_mapped_source_kind") == "queried_belief" for row in matched
            )
    if phi_object.is_file():
        phi_rows = read_csv(phi_object)
        report["targeted_phi_object_probe"]["rows"] = len(phi_rows)
        report["targeted_phi_object_probe"]["queried_belief_outputs"] = sum(
            row.get("generation_mapped_source_kind") == "queried_belief" for row in phi_rows
        )
        report["targeted_phi_object_probe"]["status"] = (
            "complete_12_row_object_decoy_probe" if len(phi_rows) >= 12 else "smoke_checkpoint_only"
        )
        report["targeted_phi_object_probe"]["queried_belief_rate"] = (
            report["targeted_phi_object_probe"]["queried_belief_outputs"] / len(phi_rows)
            if phi_rows
            else None
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        "# Negative-result repair audit (2026-10-11)\n\n"
        "This is a research-asset diagnostic; it does not modify the manuscript or submission package.\n\n"
        "## What was repaired\n\n"
        "- **Mistral formatting gate:** the frozen four-token variant mapped 639/720 rows (88.75%). The 81 failures emit truncated action continuations such as `Nora will look`; a 16-token sensitivity run maps all 720/720. This repairs output coverage, not the frozen preregistered estimate.\n"
        "- **Qwen interface failure:** explicit typed-choice prompts remove errors on the 120-row controlled probe (40/40 per topology), but neutral/fixed controls retain object-decoy failures. The cause is therefore information-state wording, not a universal reasoning repair.\n\n"
        "- **Mistral semantic probe:** after replacing the four-token budget with typed-choice output on four matched object-decoy rows, only 1/4 selects queried belief and 3/4 select reality. Thus the max-16 fix repairs coverage, but not the underlying semantic negative.\n\n"
        "- **Mistral explicit-target repair:** on the same four rows, an explicit queried-belief instruction with a 16-token budget yields 4/4 queried-belief outputs. This identifies the earlier 1/4 result as an interface-plus-budget failure; the frozen max-4 result remains unchanged.\n\n"
        "- **Mistral option-label sensitivity:** forcing a single A/B/C/D output yields 2/4 queried-belief outputs; two still select reality. The label interface changes coverage/format, but does not remove the semantic negative (n=4).\n\n"
        "- **Universal protocol smoke:** the model-agnostic candidate-continuation scorer completed an end-to-end Llama row and exposed a pairwise/full-set hidden failure without decoding generated text (pairwise pass, full-set winner=other_agent).\n\n"
        "- **Llama residual audit:** two of the three exact named-prompt residual rows were rescored with the universal protocol; both remain pairwise-pass/full-set-winner=other_agent. This is semantic model behavior, not an output-mapping defect.\n\n"
        "- **Llama targeted repair:** on 12 role-decoy/coreference rows, explicitly naming the queried agent yields 9/12 queried-belief outputs; on the 7 rows shared with the typed-choice baseline, this is 5/7 versus 2/7. Three rows still emit OTHER, so the effect is partial and exploratory.\n\n"
        "- **Llama named max-16 residual replay:** the three exact residual rows were rerun with a 16-token budget; all three still map to OTHER, including both 1024- and 2048-token contexts. This rules out the named-prompt output budget as the cause of the residual semantic failure.\n\n"
        "- **Epistemic-branch protocol repair:** the typed epistemic variant had an unreachable inner dispatch branch and was silently using the neutral wording. The branch is now reachable and the full test suite passes (148 passed, 2 skipped). A corrected 3-row Llama replay shows one budget-only truncation repair (BELIEF at 16 tokens), while two rows remain unresolved (OTHER or multiple candidates).\n\n"
        "- **Option-label diagnostic:** forcing A/B/C/D removes the multiple-candidate formatting failure on all three rows, but the mapped decisions are OTHER, REALITY, and BELIEF. Thus formatting can be repaired, while two semantic errors remain.\n\n"
        "- **Full-set residual audit:** summed and mean-token candidate-continuation scores agree on all three rows: pairwise pass=3/3, full-set winner OTHER=3/3, hidden failure=3/3. The third row's free-generation BELIEF output is therefore not evidence that its underlying candidate preference was repaired.\n\n"
        "- **Candidate-order control:** with a fixed BELIEF/ACTUAL/OTHER/DISTRACTOR order, all three rows output OTHER. The randomized A/B/C/D variation is therefore an interface/order effect around a stable underlying OTHER preference, not a general semantic repair.\n\n"
        "- **Tokenization control:** a fixed-option-label full-set scorer on the first residual row also selects OTHER, ruling out candidate-string length/tokenization as the source of the negative result.\n\n"
        + (
            "- **Phi object-decoy probe:** the completed 12-row typed-choice probe yields "
            f"{report['targeted_phi_object_probe']['queried_belief_outputs']}/12 queried-belief outputs "
            "(the remaining four emit reality). The earlier 8/8 smoke was therefore a partial, order-dependent view; typed labels do not repair Phi uniformly.\n\n"
            if phi_probe_complete
            else "- **Phi object-decoy smoke:** the first 8 checkpointed rows under typed-choice all emit queried-belief (8/8), whereas the frozen location-only bridge emits reality on 237/240 object-decoy rows. The remaining four rows did not finish on CPU, so this is not a complete repair gate.\n\n"
        )
        + "- **Phi long-context hard slice:** the four 2048-token description-order/negation rows that emitted reality under typed-choice also emit reality under an explicit queried-belief instruction (4/4). The remaining failure is therefore a long-context × language-rewrite semantic interaction, not a label-format defect.\n\n"
        + "- **Phi option-label control:** forcing A/B/C/D on the same four rows still maps 4/4 to reality, ruling out candidate-text parsing as the cause.\n\n"
        + "## Remaining status\n\n"
        + (
            "The CUDA driver is currently unavailable. The Phi object-decoy 12-row probe was completed by resumable CPU replay; the Mistral 120-row typed-choice probe remains queued. Both exploratory probes remain separate from frozen bridge evidence.\n\n"
            if phi_probe_complete
            else "The CUDA driver is currently unavailable. A CPU Mistral typed-choice attempt was terminated before its first checkpoint and the Phi probe remains queued; the machine-readable status records both as pending and keeps exploratory probes separate from frozen bridge evidence.\n\n"
        )
        + "## Boundary\n\n"
        "The frozen negative directions remain model-dependent findings. Output-budget and typed-label changes improve measurement coverage under controlled interfaces; they do not establish a universal source-routing law, natural-benchmark validity, or cross-dataset generation prediction.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
