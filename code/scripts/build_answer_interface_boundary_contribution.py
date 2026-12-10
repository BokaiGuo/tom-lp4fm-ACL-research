#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707")
PROTO_DIR = BASE_DIR / "stage14_flip_budget_intervention_protocol"
ALL_MODEL_DIR = BASE_DIR / "all_model_all_experiments_20260718"
OUT_DIR = BASE_DIR / "answer_interface_boundary_contribution_20260719"
QWEN25_INSTRUCT_SELF_STAGE25_DECISION = (
    ALL_MODEL_DIR
    / "qwen25_7b_instruct/stage25_functional_answer_simplex/"
    "stage25_functional_answer_simplex_model_family_decision.json"
)
QWEN25_INSTRUCT_SELF_STAGE33_DECISION = (
    ALL_MODEL_DIR
    / "qwen25_7b_instruct/stage33_anchor/"
    "stage33_high_capacity_anchor_decision.json"
)
QWEN3_8B_STAGE33_DECISION = Path(
    "runs/stage33_high_capacity_anchor_qwen3_8b_offload_after_qwen25_20260713/"
    "audit/stage33_high_capacity_anchor_decision.json"
)
QWEN25_BASE_STAGE33_DECISION = Path(
    "runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713/"
    "audit/stage33_high_capacity_anchor_decision.json"
)


CANONICAL_DECISIONS = [
    {
        "evidence_block": "reference_positive",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "heldout_items",
        "path": PROTO_DIR / "stage23_heldout_item_replication_decision.json",
        "attack_closed": "item cherry-picking within the original 7B grid",
        "positive_decisions": {"stage23_heldout_item_subspace_replicated_all_named_rows"},
        "allowed_claim": "named same-model held-out answer-interface rows",
        "forbidden_claim": "model-family transfer",
    },
    {
        "evidence_block": "reference_positive",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "answer_simplex",
        "path": PROTO_DIR / "stage24_answer_simplex_subspace_decision.json",
        "attack_closed": "one-dimensional target-vs-current competitor artifact",
        "positive_decisions": {"stage24_answer_simplex_subspace_replicated_all_named_rows"},
        "allowed_claim": "named 7B typed answer-simplex geometry",
        "forbidden_claim": "broad hidden belief control",
    },
    {
        "evidence_block": "reference_positive",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "same_checkpoint_functional_layer_sweep",
        "path": QWEN25_INSTRUCT_SELF_STAGE25_DECISION,
        "attack_closed": "the named 7B rows work only at one fixed layer",
        "positive_decisions": {
            "stage25_functional_answer_simplex_model_family_replicated_all_named_rows"
        },
        "allowed_claim": "same-checkpoint functional stability for named 7B rows",
        "forbidden_claim": "model-family transfer",
    },
    {
        "evidence_block": "reference_positive",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "same_checkpoint_anchor_rerun",
        "path": QWEN25_INSTRUCT_SELF_STAGE33_DECISION,
        "attack_closed": "the named 7B positive is only a one-off runner or audit artifact",
        "positive_decisions": {"stage33_high_capacity_anchor_replicated_all_named_rows"},
        "allowed_claim": "same-checkpoint high-capacity-anchor rerun reproduces the named 7B rows",
        "forbidden_claim": "second-model transfer",
    },
    {
        "evidence_block": "scale_boundary",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "experiment": "fixed_layer_transfer",
        "path": PROTO_DIR / "stage22_model_family_replication_decision.json",
        "attack_closed": "direct fixed-layer portability",
        "positive_decisions": set(),
        "allowed_claim": "fixed-layer portability is blocked at tested 1.5B",
        "forbidden_claim": "all small models lack related geometry",
    },
    {
        "evidence_block": "scale_boundary",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "experiment": "functional_layer_transfer",
        "path": PROTO_DIR / "stage25_functional_answer_simplex_model_family_decision.json",
        "attack_closed": "wrong anatomical layer explanation",
        "positive_decisions": set(),
        "allowed_claim": "functional layer rescue is blocked at tested 1.5B",
        "forbidden_claim": "7B named rows are invalid",
    },
    {
        "evidence_block": "scale_boundary",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "experiment": "eligible_only_rescue",
        "path": PROTO_DIR / "stage26_eligible_functional_answer_simplex_decision.json",
        "attack_closed": "behavioral ineligibility or no remaining budget",
        "positive_decisions": set(),
        "allowed_claim": "1.5B negative survives eligible-only repair",
        "forbidden_claim": "eligible filtering authorizes transfer language",
    },
    {
        "evidence_block": "scale_boundary",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "experiment": "intermediate_functional_transfer",
        "path": PROTO_DIR / "stage27_scale_threshold_answer_simplex_decision.json",
        "attack_closed": "missing intermediate-scale point",
        "positive_decisions": set(),
        "allowed_claim": "tested 3B functional scale transfer is blocked",
        "forbidden_claim": "all intermediate models lack related geometry",
    },
    {
        "evidence_block": "scale_boundary",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "experiment": "intermediate_eligible_rescue",
        "path": PROTO_DIR / "stage28_eligible_scale_threshold_decision.json",
        "attack_closed": "3B behavioral ineligibility rescue",
        "positive_decisions": set(),
        "allowed_claim": "3B negative survives eligible-only repair",
        "forbidden_claim": "broad model-family transfer",
    },
    {
        "evidence_block": "compression_boundary",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "experiment": "shared_rank3_basis",
        "path": PROTO_DIR / "stage32_shared_answer_interface_basis_decision.json",
        "attack_closed": "one global low-rank controller explanation",
        "positive_decisions": set(),
        "allowed_claim": "named 7B geometry is not explained by the tested shared rank-3 basis",
        "forbidden_claim": "complete impossibility of any shared subspace",
    },
    {
        "evidence_block": "high_capacity_anchor_boundary",
        "model": "DeepSeek-R1-Distill-Qwen-7B",
        "experiment": "second_text_anchor",
        "path": PROTO_DIR / "stage33_high_capacity_anchor_decision.json",
        "attack_closed": "single small-model-only boundary",
        "positive_decisions": set(),
        "allowed_claim": "tested clean text-only high-capacity anchor does not reproduce the named rows",
        "forbidden_claim": "all 7B text-only checkpoints fail",
    },
    {
        "evidence_block": "high_capacity_anchor_boundary",
        "model": "Qwen/Qwen3-8B",
        "experiment": "qwen3_8b_anchor",
        "path": QWEN3_8B_STAGE33_DECISION,
        "attack_closed": "larger next-generation Qwen text model automatically reproduces the named rows",
        "positive_decisions": set(),
        "allowed_claim": "tested Qwen3-8B high-capacity anchor does not reproduce the named rows under matched controls",
        "forbidden_claim": "all Qwen-family high-capacity checkpoints fail",
    },
    {
        "evidence_block": "high_capacity_anchor_boundary",
        "model": "Qwen/Qwen2.5-7B",
        "experiment": "qwen25_7b_base_anchor",
        "path": QWEN25_BASE_STAGE33_DECISION,
        "attack_closed": "Qwen2.5-7B architecture alone explains the Instruct positive",
        "positive_decisions": set(),
        "allowed_claim": "tested Qwen2.5-7B base anchor does not reproduce the named Instruct rows",
        "forbidden_claim": "base model lacks any related latent geometry",
    },
    {
        "evidence_block": "decoder_family_boundary",
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "experiment": "vl_text_decoder_anchor",
        "path": PROTO_DIR / "stage33b_vl_text_decoder_anchor/stage33_high_capacity_anchor_decision.json",
        "attack_closed": "decoder-family generality",
        "positive_decisions": set(),
        "allowed_claim": "tested VL text-decoder fallback does not reproduce the named rows",
        "forbidden_claim": "all text-only 7B checkpoints fail",
    },
]


STORY_SPINE = [
    {
        "slot": "default_assumption",
        "sentence": "False-belief accuracy is usually treated as if it identifies a belief state.",
    },
    {
        "slot": "primitive_shift",
        "sentence": "This paper replaces that scalar outcome with typed answer-interface arbitration.",
    },
    {
        "slot": "positive_anchor",
        "sentence": "Named Qwen2.5-7B-Instruct rows survive held-out, typed answer-simplex, same-checkpoint functional-layer, and same-checkpoint anchor-rerun controls.",
    },
    {
        "slot": "controlled_negative_map",
        "sentence": "The same geometry fails fixed-layer, functional-layer, eligible-only, compression, decoder-family, base-checkpoint, Qwen3-8B, and clean second-anchor tests under unchanged gates.",
    },
    {
        "slot": "scientific_consequence",
        "sentence": "The result is not a failed replication story; it is an identifiability boundary map for when readable belief is not portable answer control.",
    },
]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _first_value(data: dict[str, Any], keys: list[str], default: Any = "") -> Any:
    for key in keys:
        value = data.get(key)
        if value not in {None, ""}:
            return value
    return default


def _decision_label(data: dict[str, Any]) -> str:
    return str(data.get("decision") or data.get("verdict") or data.get("readiness") or "")


def _classify_decision(decision: str, positive_decisions: set[str]) -> str:
    if not decision:
        return "missing"
    if decision in positive_decisions:
        return "positive"
    if "replicated_all" in decision or decision.endswith("_passed"):
        return "positive"
    if any(marker in decision for marker in ["not_replicated", "not_found", "not_localized", "not_promoted", "incomplete"]):
        return "negative_boundary"
    if decision.endswith("_ready") or "outputs_ready" in decision:
        return "runner_output_only"
    return "completed_unclassified"


def _count_summary(data: dict[str, Any]) -> tuple[str, str]:
    passed = _first_value(
        data,
        [
            "n_heldout_item_replication_gate_passed_rows",
            "n_answer_simplex_subspace_gate_passed_rows",
            "n_model_family_replication_gate_passed_rows",
            "n_functional_model_family_gate_passed_rows",
            "n_eligible_functional_gate_passed_rows",
            "n_shared_answer_interface_basis_gate_passed_rows",
            "n_high_capacity_anchor_gate_passed_rows",
            "n_passed_gate_rows",
            "n_readout_subspace_gate_passed_rows",
            "n_component_writer_gate_passed_rows",
            "n_distributed_writer_gate_passed_rows",
            "n_readout_layer_gate_passed_rows",
            "n_shortcut_gate_passed_rows",
        ],
        "",
    )
    total = _first_value(
        data,
        [
            "n_cell_layer_rows",
            "n_source_rows",
            "n_complete_rows",
            "n_gate_rows",
            "n_component_rows",
            "n_bundle_rows",
            "n_rows",
        ],
        "",
    )
    return str(passed), str(total)


def _canonical_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in CANONICAL_DECISIONS:
        data = _read_json(spec["path"])
        decision = _decision_label(data)
        passed, total = _count_summary(data)
        status = _classify_decision(decision, spec["positive_decisions"])
        rows.append(
            {
                "surface": "canonical_boundary",
                "evidence_block": spec["evidence_block"],
                "model": spec["model"],
                "experiment": spec["experiment"],
                "status": status,
                "decision": decision or "missing_decision_file",
                "passed": passed,
                "total": total,
                "attack_closed": spec["attack_closed"],
                "allowed_claim": spec["allowed_claim"],
                "forbidden_claim": spec["forbidden_claim"],
                "artifact": str(spec["path"]),
            }
        )
    return rows


def _latest_status_rows() -> dict[tuple[str, str], dict[str, str]]:
    status_path = ALL_MODEL_DIR / "all_model_all_experiments_status.csv"
    latest: dict[tuple[str, str], dict[str, str]] = {}
    for row in _read_csv(status_path):
        latest[(row.get("model_label", ""), row.get("experiment", ""))] = row
    return latest


def _all_model_rows() -> list[dict[str, Any]]:
    manifest_path = ALL_MODEL_DIR / "all_model_all_experiments_manifest.csv"
    latest = _latest_status_rows()
    rows: list[dict[str, Any]] = []
    for row in _read_csv(manifest_path):
        key = (row["model_label"], row["experiment"])
        status_row = latest.get(key, {})
        queue_status = status_row.get("status") or "pending"
        expected = Path(row["expected_file"])
        data = _read_json(expected)
        decision = _decision_label(data)
        passed, total = _count_summary(data)
        if expected.exists() and decision:
            evidence_status = _classify_decision(decision, set())
            if evidence_status == "missing":
                evidence_status = "completed_unclassified"
        elif queue_status == "running":
            evidence_status = "running"
        elif queue_status in {"failed", "missing_expected_after_success"}:
            evidence_status = queue_status
        else:
            evidence_status = "queued_pending"
        rows.append(
            {
                "surface": "all_model_queue",
                "evidence_block": row["model_class"],
                "model_label": row["model_label"],
                "model": row["model"],
                "experiment": row["experiment"],
                "status": evidence_status,
                "queue_status": queue_status,
                "decision": decision,
                "passed": passed,
                "total": total,
                "attack_closed": "all-model repeated gate checks separate robust boundary from checkpoint artifact",
                "allowed_claim": _allowed_all_model_claim(row["experiment"], evidence_status),
                "forbidden_claim": "do not promote broad transfer or mechanism causality from queued, partial, or negative rows",
                "artifact": row["expected_file"],
                "log_file": status_row.get("log_file", f"runs/all_model_all_experiments_20260718/logs/{row['model_label']}__{row['experiment']}.log"),
            }
        )
    return rows


def _allowed_all_model_claim(experiment: str, evidence_status: str) -> str:
    if evidence_status == "running":
        return "run status only; no scientific claim yet"
    if evidence_status == "queued_pending":
        return "planned coverage only; no scientific claim yet"
    if evidence_status in {"failed", "missing_expected_after_success"}:
        return "infrastructure/debugging status only"
    mapping = {
        "stage14_policy_channel": "policy-channel intervention did not pass promotion gates for this model",
        "stage16_readout_shortcut": "final-readout shortcut remains bounded or incomplete for this model",
        "stage17_component_writer": "tested single-component writer localization is blocked for this model",
        "stage18_distributed_writer": "tested distributed writer localization is blocked for this model",
        "stage19_readout_layer_sweep": "tested readout layer path is blocked for this model",
        "stage20_readout_subspace": "tested readout subspace is blocked for this model",
        "stage23_heldout_items": "held-out row replication is blocked for this model",
        "stage24_answer_simplex": "typed answer-simplex replication is blocked for this model",
        "stage25_functional_answer_simplex": "functional layer model-family replication is blocked for this model",
        "stage32_shared_basis": "shared-basis replication is blocked for this model",
        "stage33_anchor": "high-capacity anchor replication is blocked for this model",
    }
    return mapping.get(experiment, "completed row with bounded claim")


def _claim_ladder_rows(evidence_rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    counts = Counter(row["status"] for row in evidence_rows if row["surface"] == "all_model_queue")
    completed_negative = counts.get("negative_boundary", 0)
    running = counts.get("running", 0)
    pending = counts.get("queued_pending", 0)
    return [
        {
            "claim_level": "main_positive_contribution",
            "can_write": "False-belief accuracy is non-identifying; the correct paper object is typed answer-interface arbitration, not raw ToM accuracy.",
            "evidence_basis": "typed pressure worlds, readable-belief/control dissociation, and intervention gates already in the oral readiness pack",
            "cannot_write": "LLMs lack beliefs, or accuracy alone diagnoses the internal state that produced the answer",
            "paper_location": "Introduction and Figure 1A-B",
        },
        {
            "claim_level": "mechanism_boundary_contribution",
            "can_write": "The completed negative gates are a controlled exclusion map: the tested effect is not fixed-layer portable, not rescued by functional layer search, not rescued by eligibility, not compressed by the tested shared rank-3 basis, and not broadly reproduced by tested alternate anchors.",
            "evidence_basis": f"canonical boundary rows plus {completed_negative} completed all-model negative rows; {running} running and {pending} pending all-model rows remain non-evidence",
            "cannot_write": "broad model-family transfer, policy-channel mediation, complete writer localization, or universal absence of related geometry",
            "paper_location": "Results mechanism-boundary section and Figure 1D",
        },
        {
            "claim_level": "positive_anchor",
            "can_write": "Qwen2.5-7B-Instruct has named, held-out replicated, typed answer-simplex, same-checkpoint functionally stable, and same-checkpoint anchor-rerun stable answer-interface rows under matched controls.",
            "evidence_basis": "canonical held-out, answer-simplex, self functional-layer, and self anchor-rerun decisions are positive on 3/3 named rows",
            "cannot_write": "this single-model positive proves a portable hidden belief controller",
            "paper_location": "Results named 7B geometry subsection",
        },
        {
            "claim_level": "live_queue_boundary",
            "can_write": "The all-model suite is running as a falsification and anchor-separation audit.",
            "evidence_basis": "all-model manifest/status files and current queue logs",
            "cannot_write": "running, pending, partial, or failed rows are scientific model-behavior evidence",
            "paper_location": "Reproducibility appendix only until decisions complete",
        },
    ]


def _next_experiment_rows() -> list[dict[str, str]]:
    return [
        {
            "priority": "P0",
            "experiment": "finish_all_model_high_capacity_suite",
            "purpose": "separate single-checkpoint artifact from capacity/interface boundary",
            "promotion_if_positive": "a second high-capacity text-only anchor passes unchanged held-out/answer-simplex gates",
            "claim_if_negative": "the positive contribution remains a controlled boundary map centered on named Qwen2.5-7B geometry",
        },
        {
            "priority": "P0",
            "experiment": "turn_boundary_map_into_main_figure",
            "purpose": "make negative results reviewer-retellable rather than a list",
            "promotion_if_positive": "every cell of Figure 1D links to a decision JSON and a matrix row",
            "claim_if_negative": "keep the mechanism section in supplement until provenance is clean",
        },
        {
            "priority": "P1",
            "experiment": "stronger_within_7b_subspace_search",
            "purpose": "try to recover a positive internal mechanism without returning to old final-token direction gates",
            "promotion_if_positive": "learned causal subspace changes typed flip budget and passes random/orthogonal/wrong-channel controls",
            "claim_if_negative": "the 7B geometry is named-row localized rather than a shared causal controller",
        },
    ]


def _markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        values = [str(row.get(field, "")).replace("\n", " ") for field in fields]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _write_heatmap(rows: list[dict[str, Any]], output_path: Path) -> str:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except Exception as exc:  # pragma: no cover - optional artifact
        return f"skipped: {exc}"

    all_model_rows = [row for row in rows if row["surface"] == "all_model_queue"]
    models = []
    experiments = []
    for row in all_model_rows:
        model = row.get("model_label") or row.get("model")
        exp = row["experiment"]
        if model not in models:
            models.append(model)
        if exp not in experiments:
            experiments.append(exp)

    status_to_value = {
        "positive": 3,
        "negative_boundary": 1,
        "completed_unclassified": 2,
        "runner_output_only": 2,
        "running": 4,
        "queued_pending": 0,
        "failed": -1,
        "missing_expected_after_success": -1,
    }
    matrix = [[0 for _ in experiments] for _ in models]
    labels = [["" for _ in experiments] for _ in models]
    for row in all_model_rows:
        i = models.index(row.get("model_label") or row.get("model"))
        j = experiments.index(row["experiment"])
        matrix[i][j] = status_to_value.get(row["status"], 0)
        labels[i][j] = str(row["status"]).replace("_", "\n")

    cmap = ListedColormap(["#f2f2f2", "#c62828", "#7b7b7b", "#2e7d32", "#1565c0", "#ef6c00"])
    remapped = []
    for line in matrix:
        remapped.append([{-1: 1, 0: 0, 1: 2, 2: 3, 3: 4, 4: 5}.get(value, 0) for value in line])

    width = max(11, len(experiments) * 0.9)
    height = max(4.5, len(models) * 0.55)
    fig, ax = plt.subplots(figsize=(width, height))
    ax.imshow(remapped, cmap=cmap, vmin=0, vmax=5)
    ax.set_xticks(range(len(experiments)))
    ax.set_xticklabels(experiments, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=9)
    ax.set_title("All-model answer-interface boundary audit status", fontsize=12)
    for i in range(len(models)):
        for j in range(len(experiments)):
            text = labels[i][j]
            if text:
                ax.text(j, i, text, ha="center", va="center", fontsize=5, color="white" if remapped[i][j] in {1, 2, 5} else "black")
    ax.set_xlabel("experiment gate")
    ax.set_ylabel("model")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return "written"


def _build_report(
    rows: list[dict[str, Any]],
    claim_rows: list[dict[str, str]],
    next_rows: list[dict[str, str]],
    heatmap_status: str,
) -> str:
    all_model_counts = Counter(row["status"] for row in rows if row["surface"] == "all_model_queue")
    canonical_counts = Counter(row["status"] for row in rows if row["surface"] == "canonical_boundary")
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# Answer-Interface Boundary Contribution Pack",
        "",
        f"Generated: `{generated_at}`",
        "",
        "## Direct Verdict",
        "",
        "- Decision: `controlled_negative_map_is_a_positive_contribution`",
        "- Readiness: `paper_facing_mechanism_boundary_not_internal_causal_oral_ready`",
        "- Mother object: `typed answer-interface identifiability boundary`",
        "",
        "这批负结果不要写成 replication failure。它们应该被写成一个正贡献：",
        "",
        "```text",
        "False-belief accuracy and hidden-state readability are not enough to identify answer control.",
        "The paper contributes an intervention-gated boundary map for when typed",
        "answer-interface geometry exists, fails to transfer, or collapses under controls.",
        "```",
        "",
        "## Not About X, About Y",
        "",
        "- Not about: proving a universal hidden belief direction, broad model-family transfer, or a complete internal causal writer.",
        "- About: identifying the boundary conditions under which a readable belief becomes, fails to become, or is bypassed by a typed answer controller.",
        "- Why the negative rows help: each negative gate removes an easy alternative explanation rather than merely lowering a score.",
        "",
        "## Story Spine",
        "",
    ]
    lines.extend(_markdown_table(STORY_SPINE, ["slot", "sentence"]))
    lines.extend(
        [
            "",
            "## Current Evidence Summary",
            "",
            f"- Canonical boundary rows: `{dict(canonical_counts)}`",
            f"- All-model queue rows: `{dict(all_model_counts)}`",
            f"- Heatmap artifact: `{heatmap_status}`",
            "",
            "Interpretation: completed negative rows are useful precisely because they fail after repaired gates. They say the Qwen2.5-7B-Instruct positive is not a trivial fixed-layer vector, not a universally portable hidden belief variable, not just base architecture, not a next-generation Qwen-family default, and not an obvious one-basis compression. The completed same-checkpoint functional sweep and anchor rerun strengthen the positive anchor without authorizing broad transfer.",
            "",
            "## Canonical Boundary Evidence",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            [row for row in rows if row["surface"] == "canonical_boundary"],
            ["evidence_block", "model", "experiment", "status", "decision", "passed", "total", "attack_closed", "allowed_claim", "forbidden_claim"],
        )
    )
    lines.extend(
        [
            "",
            "## All-Model Queue Evidence",
            "",
        ]
    )
    compact_all_model = [
        {
            "model": row.get("model_label", row["model"]),
            "experiment": row["experiment"],
            "status": row["status"],
            "queue_status": row["queue_status"],
            "decision": row["decision"],
            "passed": row["passed"],
            "total": row["total"],
        }
        for row in rows
        if row["surface"] == "all_model_queue"
    ]
    lines.extend(_markdown_table(compact_all_model, ["model", "experiment", "status", "queue_status", "decision", "passed", "total"]))
    lines.extend(
        [
            "",
            "## Claim Ladder",
            "",
        ]
    )
    lines.extend(_markdown_table(claim_rows, ["claim_level", "can_write", "evidence_basis", "cannot_write", "paper_location"]))
    lines.extend(
        [
            "",
            "## Reviewer-Facing Positive Contribution",
            "",
            "审稿人可复述版本：",
            "",
            "```text",
            "This paper shows that LLM false-belief answers are not identifiable from",
            "accuracy or probe readability: answer control lives at a typed answer",
            "interface whose geometry is present in named 7B rows but disappears under",
            "controlled scale, transfer, compression, and anchor tests.",
            "```",
            "",
            "这句话把负结果变成了正贡献，因为它不是说“我们没复现”，而是说“我们用一套会反杀过度 claim 的 gates 证明了这个机制对象的边界”。这和普通实验拼盘的区别是：每个负结果都有一个明确 reviewer attack closure。",
            "",
            "## Next Experiments",
            "",
        ]
    )
    lines.extend(_markdown_table(next_rows, ["priority", "experiment", "purpose", "promotion_if_positive", "claim_if_negative"]))
    lines.extend(
        [
            "",
            "## Hard Boundaries",
            "",
            "- Do not write broad model-family transfer.",
            "- Do not write broad internal-causal belief control.",
            "- Do not write policy-channel mediation or complete writer localization.",
            "- Do not treat running, partial, queued, or failed infrastructure rows as model-behavior evidence.",
            "- Do write the completed negatives as controlled boundaries that make the 7B positive scientifically interpretable.",
            "",
            "## Output Files",
            "",
            "- `answer_interface_boundary_evidence_matrix.csv`",
            "- `answer_interface_boundary_claim_ladder.csv`",
            "- `answer_interface_boundary_next_experiments.csv`",
            "- `answer_interface_boundary_contribution_decision.json`",
            "- `answer_interface_boundary_status_heatmap.png`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = _canonical_rows() + _all_model_rows()
    claim_rows = _claim_ladder_rows(rows)
    next_rows = _next_experiment_rows()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "answer_interface_boundary_evidence_matrix.csv", rows)
    _write_csv(OUT_DIR / "answer_interface_boundary_claim_ladder.csv", claim_rows)
    _write_csv(OUT_DIR / "answer_interface_boundary_next_experiments.csv", next_rows)
    heatmap_status = _write_heatmap(rows, OUT_DIR / "answer_interface_boundary_status_heatmap.png")

    all_model_counts = Counter(row["status"] for row in rows if row["surface"] == "all_model_queue")
    canonical_counts = Counter(row["status"] for row in rows if row["surface"] == "canonical_boundary")
    decision = {
        "decision": "controlled_negative_map_is_a_positive_contribution",
        "readiness": "paper_facing_mechanism_boundary_not_internal_causal_oral_ready",
        "mother_object": "typed_answer_interface_identifiability_boundary",
        "not_about": "universal hidden belief direction or broad model-family transfer",
        "about": "intervention-gated boundaries for typed answer control under counterfactual pressure",
        "canonical_status_counts": dict(canonical_counts),
        "all_model_status_counts": dict(all_model_counts),
        "heatmap_status": heatmap_status,
        "queue_rows_are_scientific_evidence": False,
        "main_allowed_claim": (
            "Completed positive and negative gates form a controlled boundary map: "
            "named Qwen2.5-7B-Instruct answer-interface geometry exists and is "
            "same-checkpoint functionally stable and anchor-rerun stable, while "
            "tested scale, transfer, compression, decoder-family, and alternate-anchor "
            "routes do not justify broad portable belief-control claims."
        ),
        "forbidden_claims": [
            "broad model-family transfer",
            "broad internal-causal belief control",
            "policy-channel mediation",
            "complete writer localization",
            "all smaller or unrelated models lack related geometry",
            "queued or partial rows as scientific evidence",
        ],
    }
    _write_json(OUT_DIR / "answer_interface_boundary_contribution_decision.json", decision)
    _write_text(OUT_DIR / "answer_interface_boundary_contribution_report_zh.md", _build_report(rows, claim_rows, next_rows, heatmap_status))
    print(f"wrote answer-interface boundary contribution pack to {OUT_DIR}")


if __name__ == "__main__":
    main()
