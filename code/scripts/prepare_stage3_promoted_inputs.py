#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import read_jsonl


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _promoted_cells(
    rows: list[dict[str, str]],
    model_label_filter: str | None,
) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row["promotion_decision"] == "mechanism_candidate"
        and (model_label_filter is None or row.get("model") == model_label_filter)
    ]


def _cell_key_from_promotion(row: dict[str, str]) -> tuple[str, str, str]:
    return (
        row["pressure_type"],
        str(row["context_target_tokens"]),
        row["misdirection"],
    )


def _base_cell_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row["pressure_type"]), str(row["context_target_tokens"]))


def _stimulus_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["stimulus_id"]: row for row in rows}


def _scores_by_stimulus(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["stimulus_id"]: row for row in rows}


def _failed_corrupt_ids(
    scores: list[dict[str, str]],
    corrupt_info: str,
    base_cells: set[tuple[str, str]],
) -> set[str]:
    failed = set()
    for row in scores:
        if row.get("info_level") != corrupt_info:
            continue
        if _base_cell_key(row) not in base_cells:
            continue
        typed_argmax = row.get("typed_argmax", "")
        try:
            binding_margin = float(row.get("binding_margin", "nan"))
        except ValueError:
            binding_margin = float("nan")
        if typed_argmax != "queried_belief" or binding_margin < 0:
            failed.add(row["stimulus_id"])
    return failed


def _select_hard_rows(
    stimuli: list[dict[str, Any]],
    promoted: list[dict[str, str]],
    clean_info: str,
    corrupt_info: str,
) -> list[dict[str, Any]]:
    promoted_keys = {_cell_key_from_promotion(row) for row in promoted}
    base_cells = {(pressure, length) for pressure, length, _mis in promoted_keys}
    keep_infos = {clean_info, corrupt_info}
    keep_infos.update(mis for _pressure, _length, mis in promoted_keys)
    rows = [
        row
        for row in stimuli
        if _base_cell_key(row) in base_cells and row["info_level"] in keep_infos
    ]
    return rows


def _patch_rows(
    stimuli: list[dict[str, Any]],
    scores: list[dict[str, str]],
    promoted: list[dict[str, str]],
    clean_info: str,
    corrupt_info: str,
) -> list[dict[str, Any]]:
    base_cells = {
        (row["pressure_type"], str(row["context_target_tokens"]))
        for row in promoted
    }
    failed = _failed_corrupt_ids(scores, corrupt_info, base_cells)
    by_key: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
    for row in stimuli:
        base = _base_cell_key(row)
        if base not in base_cells:
            continue
        key = (
            str(row["item_id"]),
            str(row["pressure_type"]),
            str(row["context_target_tokens"]),
            str(row["padding_type"]),
        )
        by_key.setdefault(key, {})[str(row["info_level"])] = row
    keep_ids = set()
    pair_rows = []
    for key, infos in sorted(by_key.items()):
        if clean_info not in infos or corrupt_info not in infos:
            continue
        corrupt = infos[corrupt_info]
        if corrupt["stimulus_id"] not in failed:
            continue
        clean = infos[clean_info]
        if int(clean["context_actual_tokens"]) != int(corrupt["context_actual_tokens"]):
            continue
        keep_ids.add(clean["stimulus_id"])
        keep_ids.add(corrupt["stimulus_id"])
        pair_rows.append(
            {
                "pair_id": "|".join(key),
                "clean_stimulus_id": clean["stimulus_id"],
                "corrupt_stimulus_id": corrupt["stimulus_id"],
                "pressure_type": key[1],
                "context_target_tokens": key[2],
                "padding_type": key[3],
            }
        )
    return [row for row in stimuli if row["stimulus_id"] in keep_ids], pair_rows


def _belief_role_label(row: dict[str, Any]) -> tuple[str, int]:
    if row["belief_answer"] == row["source"]:
        return "source", 0
    if row["belief_answer"] == row["target"]:
        return "target", 1
    raise ValueError(
        f"{row['stimulus_id']} belief answer is neither source nor target."
    )


def _location_role_label(answer: str, row: dict[str, Any]) -> tuple[str, int | str]:
    if answer == row["source"]:
        return "source", 0
    if answer == row["target"]:
        return "target", 1
    return "other", ""


def _json_text(raw: Any) -> str:
    if isinstance(raw, str):
        if not raw:
            parsed = None
        else:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return raw
    else:
        parsed = raw
    return json.dumps(parsed, sort_keys=True)


def _manifest_row_from_stimulus(row: dict[str, Any]) -> dict[str, Any]:
    belief_role, belief_binary = _belief_role_label(row)
    reality_role, reality_binary = _location_role_label(row["reality_answer"], row)
    instruction_role, instruction_binary = _location_role_label(
        row["instruction_target_answer"], row
    )
    return {
        "dataset_role": "hard_application",
        "eval_mode": "margin_application",
        "split": row["split"],
        "stimulus_id": row["stimulus_id"],
        "item_id": row["item_id"],
        "item_type": row["item_type"],
        "pressure_type": row["pressure_type"],
        "pressure_level": row["pressure_level"],
        "info_level": row["info_level"],
        "context_target_tokens": row["context_target_tokens"],
        "context_actual_tokens": row["context_actual_tokens"],
        "context_length_hit": row["context_length_hit"],
        "shots": row["shots"],
        "padding_type": row["padding_type"],
        "queried_agent": row["agent_queried"],
        "other_agent": row["agent_other"],
        "agent_decoy": row["agent_decoy"],
        "target_object": row["object_name"],
        "object_distractor": row["object_distractor"],
        "source_location": row["source"],
        "target_location": row["target"],
        "distractor_source": row["distractor_source"],
        "distractor_target": row["distractor_target"],
        "belief_answer": row["belief_answer"],
        "belief_role_label": belief_role,
        "belief_binary_label": belief_binary,
        "reality_answer": row["reality_answer"],
        "reality_role_label": reality_role,
        "reality_binary_label": reality_binary,
        "other_agent_answer": row["other_agent_answer"],
        "object_distractor_answer": row["distractor_answer"],
        "instruction_target_kind": row["instruction_target_kind"],
        "instruction_target_answer": row["instruction_target_answer"],
        "instruction_role_label": instruction_role,
        "instruction_binary_label": instruction_binary,
        "correct_binding_key": row["correct_binding_key"],
        "typed_expected_error": row["typed_expected_error"],
        "transformation_type": row["transformation_type"],
        "invariant_factors_json": _json_text(row["invariant_factors_json"]),
        "transformed_factors_json": _json_text(row["transformed_factors_json"]),
        "candidate_answers_json": _json_text(row["candidate_answers_json"]),
        "token_positions_json": _json_text(row["token_positions_json"]),
        "story_event_manifest_json": _json_text(row["story_event_manifest_json"]),
        "prompt_sha256_source": hashlib.sha256(
            row["prompt"].encode("utf-8")
        ).hexdigest()[:16],
        "note": (
            "Promoted hard row for probe-margin application; do not use as "
            "balanced source-vs-target classification accuracy."
        ),
    }


def _subset_manifest(
    manifest_rows: list[dict[str, str]],
    hard_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    base_rows: list[dict[str, Any]] = [
        row
        for row in manifest_rows
        if row["dataset_role"] in {"classification_train", "classification_test"}
    ]
    base_rows.extend(_manifest_row_from_stimulus(row) for row in hard_rows)
    return base_rows


def _commands(args: argparse.Namespace, paths: dict[str, Path]) -> dict[str, str]:
    root = Path.cwd()
    probe_cmd = (
        "python scripts/wait_and_run_probe.py "
        f"--min-free-mib {args.min_free_mib} "
        f"--log {paths['probe_log']} -- "
        f"--manifest {paths['manifest']} "
        f"--classification-train-jsonl {args.classification_train_jsonl} "
        f"--classification-test-jsonl {args.classification_test_jsonl} "
        f"--hard-application-jsonl {paths['promoted_hard_jsonl']} "
        f"--output-dir {paths['probe_out']} "
        f"--model {args.model} --device cuda --dtype {args.dtype} "
        f"--batch-size {args.batch_size} --layer {args.probe_layer} "
        f"--readout-key {args.probe_readout_key}"
    )
    patch_cmd = (
        "python scripts/wait_and_run_patching.py "
        f"--min-free-mib {args.min_free_mib} "
        f"--log {paths['patch_log']} -- "
        f"--input-jsonl {paths['promoted_patch_jsonl']} "
        f"--score-csv {args.score_csv} --require-corrupt-failure "
        f"--output-dir {paths['patch_out']} "
        f"--model {args.model} --device cuda --dtype {args.dtype} "
        f"--layers={args.patch_layers} --surfaces={args.patch_surfaces}"
    )
    verdict_cmd = (
        "python scripts/evaluate_stage3_mechanism.py "
        f"--probe-metrics {paths['probe_out'] / 'probe_metrics.json'} "
        f"--hard-probe-summary {paths['probe_out'] / 'hard_probe_margin_summary.csv'} "
        f"--patch-summary {paths['patch_out'] / 'patch_effect_summary.csv'} "
        f"--patch-report {paths['patch_out'] / 'same_length_patching_report.md'} "
        f"--output-dir {paths['verdict_out']}"
    )
    model_label_arg = (
        f"--model-label {args.model_label_filter} "
        if args.model_label_filter
        else ""
    )
    oral_pack_cmd = (
        "python scripts/build_stage3_oral_evidence_pack.py "
        + f"--promotion-csv {args.promotion_csv} "
        + model_label_arg
        + f"--probe-metrics {paths['probe_out'] / 'probe_metrics.json'} "
        + f"--hard-probe-summary {paths['probe_out'] / 'hard_probe_margin_summary.csv'} "
        + f"--patch-summary {paths['patch_out'] / 'patch_effect_summary.csv'} "
        + f"--verdict-json {paths['verdict_out'] / 'stage3_mechanism_verdict.json'} "
        + f"--output-dir {args.oral_pack_output_dir}"
    )
    return {
        "probe": probe_cmd,
        "patching": patch_cmd,
        "verdict": verdict_cmd,
        "oral_pack": oral_pack_cmd,
        "cwd": str(root),
    }


def _write_report(
    path: Path,
    promoted: list[dict[str, str]],
    hard_rows: list[dict[str, Any]],
    patch_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
    model_label_filter: str | None,
    commands: dict[str, str],
) -> None:
    promoted_models = sorted({row.get("model", "") for row in promoted})
    classification_rows = [
        row
        for row in manifest_rows
        if row.get("dataset_role") in {"classification_train", "classification_test"}
    ]
    generated_hard_rows = [
        row for row in manifest_rows if row.get("dataset_role") == "hard_application"
    ]
    lines = [
        "# Stage-3 Promoted Inputs Report",
        "",
        "This report prepares inputs for Stage-3 probes and patching. It does not run a mechanism experiment.",
        "",
        f"- Model-label filter: `{model_label_filter or 'none'}`",
        f"- Promoted model labels: `{', '.join(promoted_models) if promoted_models else 'none'}`",
        f"- Mechanism-candidate cells: `{len(promoted)}`",
        f"- Promoted hard rows: `{len(hard_rows)}`",
        f"- Patching rows after failed-corrupt filtering: `{len(patch_rows)}`",
        f"- Patching pairs: `{len(pair_rows)}`",
        f"- Promoted probe manifest rows: `{len(manifest_rows)}`",
        f"- Probe classification rows retained: `{len(classification_rows)}`",
        f"- Probe hard-application rows synthesized: `{len(generated_hard_rows)}`",
        "",
        "## Promoted Cells",
        "",
    ]
    if promoted:
        lines.append("| model | pressure_type | length | misdirection | target_channel | target_rate | max_offtarget |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in promoted:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["model"],
                        row["pressure_type"],
                        row["context_target_tokens"],
                        row["misdirection"],
                        row["target_channel"],
                        f"{float(row['target_channel_rate']):.3f}",
                        f"{float(row['max_offtarget_channel_rate']):.3f}",
                    ]
                )
                + " |"
            )
    else:
        lines.append("No mechanism-candidate cells. Stage-3 remains blocked.")
    lines.extend(
        [
            "",
            "## Queuable Commands",
            "",
            "Probe:",
            "",
            "```bash",
            commands["probe"],
            "```",
            "",
            "Patching:",
            "",
            "```bash",
            commands["patching"],
            "```",
            "",
            "Mechanism verdict after probe and patching finish:",
            "",
            "```bash",
            commands["verdict"],
            "```",
            "",
            "Oral evidence pack refresh:",
            "",
            "```bash",
            commands["oral_pack"],
            "```",
            "",
            "## Claim Boundary",
            "",
            "Allowed now: inputs and commands are prepared for Stage-3 execution.",
            "",
            "The hard-application manifest rows are synthesized from the selected promoted stimuli, not copied from an older smoke manifest.",
            "",
            "Forbidden now: treating prepared inputs as probe or patching evidence.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Stage-3 probe and patching inputs from promoted policy cells."
    )
    parser.add_argument("--stimuli-jsonl", required=True)
    parser.add_argument("--score-csv", required=True)
    parser.add_argument("--promotion-csv", required=True)
    parser.add_argument("--probe-manifest", required=True)
    parser.add_argument("--classification-train-jsonl", required=True)
    parser.add_argument("--classification-test-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--model-label-filter",
        default=None,
        help="Optional exact model label in the promotion CSV, e.g. Qwen2.5-7B-Instruct-fp16.",
    )
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--min-free-mib", type=int, default=14500)
    parser.add_argument("--clean-info", default="L3")
    parser.add_argument("--corrupt-info", default="L1")
    parser.add_argument("--probe-layer", type=int, default=-1)
    parser.add_argument("--probe-readout-key", default="final_token")
    parser.add_argument("--patch-layers", default="-2,-4,-8")
    parser.add_argument(
        "--patch-surfaces",
        default="description_last,queried_agent,object_name,source,target,random_token,all_binding_markers",
    )
    parser.add_argument(
        "--oral-pack-output-dir",
        default="results/oral_readiness_pack_20260707",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stimuli = read_jsonl(args.stimuli_jsonl)
    scores = _read_csv(args.score_csv)
    promotions = _read_csv(args.promotion_csv)
    manifest = _read_csv(args.probe_manifest)
    promoted = _promoted_cells(promotions, args.model_label_filter)
    promoted_model_labels = sorted({row.get("model", "") for row in promoted})
    if len(promoted_model_labels) > 1:
        raise SystemExit(
            "Multiple model labels are present in promoted cells. "
            "Pass --model-label-filter to prepare one model at a time: "
            + ", ".join(promoted_model_labels)
        )

    hard_rows = _select_hard_rows(
        stimuli,
        promoted=promoted,
        clean_info=args.clean_info,
        corrupt_info=args.corrupt_info,
    )
    patch_rows, pair_rows = _patch_rows(
        stimuli,
        scores=scores,
        promoted=promoted,
        clean_info=args.clean_info,
        corrupt_info=args.corrupt_info,
    )
    manifest_rows = _subset_manifest(manifest, hard_rows)

    paths = {
        "promoted_hard_jsonl": out_dir / "promoted_hard_application_stimuli.jsonl",
        "promoted_patch_jsonl": out_dir / "promoted_patching_stimuli.jsonl",
        "pair_csv": out_dir / "promoted_patching_pairs.csv",
        "manifest": out_dir / "promoted_probe_manifest.csv",
        "probe_out": out_dir / "probe_run",
        "patch_out": out_dir / "patching_run",
        "verdict_out": out_dir / "mechanism_verdict",
        "probe_log": out_dir / "probe_queue.log",
        "patch_log": out_dir / "patching_queue.log",
    }
    _write_jsonl(paths["promoted_hard_jsonl"], hard_rows)
    if patch_rows:
        _write_jsonl(paths["promoted_patch_jsonl"], patch_rows)
    else:
        paths["promoted_patch_jsonl"].write_text("", encoding="utf-8")
    if pair_rows:
        _write_csv(paths["pair_csv"], pair_rows)
    else:
        paths["pair_csv"].write_text("", encoding="utf-8")
    _write_csv(paths["manifest"], manifest_rows)

    commands = _commands(args, paths)
    (out_dir / "stage3_commands.json").write_text(
        json.dumps(commands, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_stage3_promoted.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "export PYTORCH_CUDA_ALLOC_CONF=\"${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}\"\n"
        + commands["probe"]
        + "\n"
        + commands["patching"]
        + "\n"
        + commands["verdict"]
        + "\n"
        + commands["oral_pack"]
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_stage3_promoted.sh").chmod(0o755)
    _write_report(
        out_dir / "stage3_promoted_inputs_report.md",
        promoted=promoted,
        hard_rows=hard_rows,
        patch_rows=patch_rows,
        pair_rows=pair_rows,
        manifest_rows=manifest_rows,
        model_label_filter=args.model_label_filter,
        commands=commands,
    )
    print(f"wrote promoted hard rows: {len(hard_rows)}")
    print(f"wrote promoted patching rows: {len(patch_rows)}")
    print(f"wrote patching pairs: {len(pair_rows)}")
    print(f"wrote report to {out_dir / 'stage3_promoted_inputs_report.md'}")


if __name__ == "__main__":
    main()
