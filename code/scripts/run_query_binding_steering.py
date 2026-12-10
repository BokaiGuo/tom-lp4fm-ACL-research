#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_role_coded_probe import (  # noqa: E402
    _decoder_layers,
    _layer_index,
    _limit_rows,
    _limit_rows_per_label,
    _read_manifest,
    _refresh_row_token_positions,
    _resolve_readout_indices,
    _rows_with_labels,
    _train_linear_probe,
)
from run_same_length_patching import (  # noqa: E402
    CANDIDATE_KEYS,
    _answer_token_ids,
    _backbone_model,
    _binding_metrics,
    _candidate_answers,
    _score_final_hidden,
)


def _csv_values(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _csv_ints(value: str) -> set[int]:
    return {int(part) for part in _csv_values(value)}


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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
                seen.add(key)
                fields.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _tensor_sha256(tensor: Any) -> str:
    array = tensor.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _csv_optional_ints(value: str | None) -> list[int]:
    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _filter_hard_rows(
    rows: list[dict[str, Any]],
    pressure_types: set[str],
    info_levels: set[str],
    lengths: set[int],
    max_rows: int | None,
    max_per_cell: int | None,
) -> list[dict[str, Any]]:
    out = []
    counts: dict[tuple[str, str, int], int] = defaultdict(int)
    for row in rows:
        pressure = str(row["pressure_type"])
        info = str(row["info_level"])
        length = int(row["context_target_tokens"])
        if pressure_types and pressure not in pressure_types:
            continue
        if info_levels and info not in info_levels:
            continue
        if lengths and length not in lengths:
            continue
        key = (pressure, info, length)
        if max_per_cell is not None and counts[key] >= max_per_cell:
            continue
        out.append(row)
        counts[key] += 1
        if max_rows is not None and len(out) >= max_rows:
            break
    return out


def _dtype_from_arg(dtype: str) -> Any:
    import torch

    dtype_map = {
        "auto": None,
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in dtype_map:
        raise ValueError("dtype must be one of: auto, float32, float16, bfloat16")
    return dtype_map[dtype]


def _load_model_and_tokenizer(
    model_name_or_path: str,
    device: str,
    dtype: str,
) -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs: dict[str, Any] = {}
    torch_dtype = _dtype_from_arg(dtype)
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
    model.to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model, tokenizer, device


def _extract_probe_features(
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    layer: int,
    readout_key: str,
    batch_size: int,
    refresh_token_positions: bool,
    progress_prefix: str,
) -> Any:
    import torch

    if refresh_token_positions:
        rows = [_refresh_row_token_positions(row, tokenizer) for row in rows]
    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_idx = _layer_index(layer, len(decoder_layers))
    features = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = tokenizer(
            [row["prompt"] for row in batch],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        captured: dict[str, Any] = {}

        def capture_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            captured["activation"] = hidden.detach().float().cpu()

        handle = decoder_layers[layer_idx].register_forward_hook(capture_hook)
        with torch.inference_mode():
            backbone(**encoded, output_hidden_states=False, use_cache=False)
        handle.remove()
        if "activation" not in captured:
            raise RuntimeError("Target layer activation was not captured.")
        selected = captured["activation"]
        attention = encoded["attention_mask"].detach().cpu()
        sequence_length = selected.shape[1]
        for batch_index, row in enumerate(batch):
            attention_length = int(attention[batch_index].sum().item())
            indices = _resolve_readout_indices(
                row=row,
                attention_length=attention_length,
                sequence_length=sequence_length,
                readout_key=readout_key,
            )
            features.append(selected[batch_index, indices, :].mean(dim=0))
        done = min(start + batch_size, len(rows))
        print(f"{progress_prefix} extracted {done}/{len(rows)}", flush=True)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return torch.stack(features, dim=0)


def _labels(rows: list[dict[str, Any]]) -> Any:
    import torch

    return torch.tensor(
        [int(row["_belief_binary_label"]) for row in rows], dtype=torch.long
    )


def _train_direction(
    train_features: Any,
    train_labels: Any,
    test_features: Any,
    test_labels: Any,
    seed: int,
    random_direction_seeds: list[int],
    epochs: int,
    lr: float,
    weight_decay: float,
) -> dict[str, Any]:
    import torch

    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True).clamp_min(1e-6)
    train_z = (train_features - mean) / std
    test_z = (test_features - mean) / std
    probe, metrics = _train_linear_probe(
        train_z,
        train_labels,
        test_z,
        test_labels,
        seed=seed,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
    )
    random.seed(seed)
    shuffled_labels_list = train_labels.tolist()
    random.shuffle(shuffled_labels_list)
    shuffled_labels = torch.tensor(shuffled_labels_list, dtype=torch.long)
    shuffled_probe, shuffled_metrics = _train_linear_probe(
        train_z,
        shuffled_labels,
        test_z,
        test_labels,
        seed=seed + 1,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
    )
    del shuffled_probe
    weight = probe.weight.detach().float()
    raw_direction = (weight[0] - weight[1]) / std.squeeze(0)
    unit = raw_direction / raw_direction.norm().clamp_min(1e-8)
    projected = (train_features - mean).matmul(unit)
    projected_std = projected.std().clamp_min(1e-6)
    random_units = {}
    for random_direction_seed in random_direction_seeds:
        generator = torch.Generator(device=unit.device)
        generator.manual_seed(random_direction_seed)
        random_direction = torch.randn(
            unit.shape,
            dtype=unit.dtype,
            device=unit.device,
            generator=generator,
        )
        random_direction = random_direction - torch.dot(random_direction, unit) * unit
        random_direction = random_direction / random_direction.norm().clamp_min(1e-8)
        random_units[str(random_direction_seed)] = random_direction
    first_random_seed = str(random_direction_seeds[0])
    return {
        "probe": probe,
        "metrics": metrics,
        "shuffled_metrics": shuffled_metrics,
        "selectivity": metrics["test_accuracy"] - shuffled_metrics["test_accuracy"],
        "mean": mean.squeeze(0),
        "std": std.squeeze(0),
        "unit": unit,
        "projected_std": projected_std,
        "random_unit": random_units[first_random_seed],
        "random_units": random_units,
    }


def _encode(tokenizer: Any, prompt: str, device: str) -> dict[str, Any]:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    return {key: value.to(device) for key, value in encoded.items()}


def _score_logprobs_for_row(
    row: dict[str, Any],
    model: Any,
    tokenizer: Any,
    device: str,
    layer: int,
    readout_key: str,
    direction_info: dict[str, Any],
    intervention: str,
    alpha: float,
) -> tuple[dict[str, float], list[int]]:
    import torch

    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_idx = _layer_index(layer, len(decoder_layers))
    row = _refresh_row_token_positions(row, tokenizer)
    encoded = _encode(tokenizer, row["prompt"], device)
    sequence_length = int(encoded["input_ids"].shape[1])
    positions = _resolve_readout_indices(
        row=row,
        attention_length=sequence_length,
        sequence_length=sequence_length,
        readout_key=readout_key,
    )
    token_ids = _answer_token_ids(tokenizer, row)

    if intervention == "base":
        with torch.inference_mode():
            outputs = backbone(**encoded, output_hidden_states=False, use_cache=False)
        return _score_final_hidden(model, outputs.last_hidden_state[0, -1, :], token_ids), positions

    if intervention in {"erase_belief", "steer_source", "steer_target"}:
        direction = direction_info["unit"]
    elif intervention in {"erase_random", "steer_random"}:
        direction = direction_info["random_unit"]
    elif intervention.startswith("erase_random_seed"):
        direction = direction_info["random_units"][intervention.removeprefix("erase_random_seed")]
    elif intervention.startswith("steer_random_seed"):
        direction = direction_info["random_units"][intervention.removeprefix("steer_random_seed")]
    else:
        raise ValueError(f"Unknown intervention: {intervention}")

    direction = direction.to(device=device)
    center = direction_info["mean"].to(device=device)
    projected_std = direction_info["projected_std"].to(device=device)

    def intervention_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        direction_cast = direction.to(dtype=patched.dtype)
        center_cast = center.to(dtype=patched.dtype)
        step = (alpha * projected_std).to(dtype=patched.dtype)
        for position in positions:
            current = patched[:, position, :]
            if intervention in {"erase_belief", "erase_random"} or intervention.startswith(
                "erase_random_seed"
            ):
                centered = current - center_cast
                coeff = (centered.float() @ direction.float()).to(dtype=patched.dtype)
                patched[:, position, :] = current - coeff.unsqueeze(-1) * direction_cast
            elif intervention == "steer_source":
                patched[:, position, :] = current + step * direction_cast
            elif intervention == "steer_target":
                patched[:, position, :] = current - step * direction_cast
            elif intervention == "steer_random" or intervention.startswith("steer_random_seed"):
                patched[:, position, :] = current + step * direction_cast
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = decoder_layers[layer_idx].register_forward_hook(intervention_hook)
    with torch.inference_mode():
        outputs = backbone(**encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    return _score_final_hidden(model, outputs.last_hidden_state[0, -1, :], token_ids), positions


def _score_rows(
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    layer: int,
    readout_key: str,
    direction_info: dict[str, Any],
    interventions: list[str],
    alpha: float,
    progress_every: int,
) -> list[dict[str, Any]]:
    out = []
    for row_index, row in enumerate(rows, start=1):
        base_lp, positions = _score_logprobs_for_row(
            row,
            model=model,
            tokenizer=tokenizer,
            device=device,
            layer=layer,
            readout_key=readout_key,
            direction_info=direction_info,
            intervention="base",
            alpha=alpha,
        )
        base_metrics = _binding_metrics(base_lp)
        for intervention in interventions:
            current_lp, _ = _score_logprobs_for_row(
                row,
                model=model,
                tokenizer=tokenizer,
                device=device,
                layer=layer,
                readout_key=readout_key,
                direction_info=direction_info,
                intervention=intervention,
                alpha=alpha,
            )
            current_metrics = _binding_metrics(current_lp)
            result = {
                "stimulus_id": row["stimulus_id"],
                "item_id": row["item_id"],
                "pressure_type": row["pressure_type"],
                "info_level": row["info_level"],
                "context_target_tokens": row["context_target_tokens"],
                "instruction_target_kind": row["instruction_target_kind"],
                "layer": layer,
                "readout_key": readout_key,
                "positions_json": json.dumps(positions),
                "intervention": intervention,
                "alpha": alpha,
                "base_binding_margin": base_metrics["binding_margin"],
                "intervened_binding_margin": current_metrics["binding_margin"],
                "delta_binding_margin": (
                    current_metrics["binding_margin"] - base_metrics["binding_margin"]
                ),
                "base_typed_argmax": base_metrics["typed_argmax"],
                "intervened_typed_argmax": current_metrics["typed_argmax"],
            }
            for key in CANDIDATE_KEYS:
                result[f"base_{key}_logprob"] = base_lp[key]
                result[f"intervened_{key}_logprob"] = current_lp[key]
                result[f"delta_{key}_logprob"] = current_lp[key] - base_lp[key]
            candidates = _candidate_answers(row)
            for key in CANDIDATE_KEYS:
                result[f"{key}_answer"] = candidates.get(key, "")
            out.append(result)
        if progress_every > 0 and (row_index == len(rows) or row_index % progress_every == 0):
            print(f"scored {row_index}/{len(rows)} rows", flush=True)
        if str(device).startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
    return out


def _mean(values: list[float]) -> float | str:
    return sum(values) / len(values) if values else ""


def _se(values: list[float]) -> float | str:
    if len(values) <= 1:
        return ""
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(var) / math.sqrt(len(values))


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                str(row["pressure_type"]),
                str(row["info_level"]),
                int(row["context_target_tokens"]),
                str(row["intervention"]),
            )
        ].append(row)
    out = []
    for (pressure, info, length, intervention), group in sorted(groups.items()):
        binding_deltas = [float(row["delta_binding_margin"]) for row in group]
        queried_deltas = [float(row["delta_queried_belief_logprob"]) for row in group]
        reality_deltas = [float(row["delta_reality_logprob"]) for row in group]
        other_deltas = [float(row["delta_other_agent_logprob"]) for row in group]
        object_deltas = [float(row["delta_object_distractor_logprob"]) for row in group]
        changed_argmax_rate = sum(
            int(row["base_typed_argmax"] != row["intervened_typed_argmax"])
            for row in group
        ) / len(group)
        out.append(
            {
                "pressure_type": pressure,
                "info_level": info,
                "context_target_tokens": length,
                "intervention": intervention,
                "n": len(group),
                "mean_delta_binding_margin": _mean(binding_deltas),
                "se_delta_binding_margin": _se(binding_deltas),
                "mean_delta_queried_belief_logprob": _mean(queried_deltas),
                "mean_delta_reality_logprob": _mean(reality_deltas),
                "mean_delta_other_agent_logprob": _mean(other_deltas),
                "mean_delta_object_distractor_logprob": _mean(object_deltas),
                "changed_argmax_rate": changed_argmax_rate,
            }
        )
    return out


def _intervention_overview(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary:
        groups[str(row["intervention"])].append(row)
    out = []
    for intervention, group in sorted(groups.items()):
        binding = [float(row["mean_delta_binding_margin"]) for row in group]
        queried = [float(row["mean_delta_queried_belief_logprob"]) for row in group]
        competitors = [
            max(
                float(row["mean_delta_reality_logprob"]),
                float(row["mean_delta_other_agent_logprob"]),
                float(row["mean_delta_object_distractor_logprob"]),
            )
            for row in group
        ]
        out.append(
            {
                "intervention": intervention,
                "n_groups": len(group),
                "mean_delta_binding_margin": _mean(binding),
                "mean_delta_queried_belief_logprob": _mean(queried),
                "mean_max_competitor_delta_logprob": _mean(competitors),
                "mean_queried_minus_max_mean_competitor_delta": _mean(
                    [q - c for q, c in zip(queried, competitors)]
                ),
                "mean_selective_queried_delta": _mean(
                    [q - c for q, c in zip(queried, competitors)]
                ),
            }
        )
    return out


def _write_report(
    output_dir: Path,
    args: argparse.Namespace,
    probe_info: dict[str, Any],
    hard_rows: list[dict[str, Any]],
    overview: list[dict[str, Any]],
) -> None:
    overview_by_name = {row["intervention"]: row for row in overview}
    lines = [
        "# Query-Binding Direction Intervention Report",
        "",
        f"- Model: `{args.model}`",
        f"- Layer: `{args.layer}`",
        f"- Readout key: `{args.readout_key}`",
        f"- Hard rows: `{len(hard_rows)}`",
        f"- Alpha: `{args.alpha}`",
        f"- Probe test accuracy: `{probe_info['metrics']['test_accuracy']:.4f}`",
        f"- Shuffled test accuracy: `{probe_info['shuffled_metrics']['test_accuracy']:.4f}`",
        f"- Probe selectivity: `{probe_info['selectivity']:.4f}`",
        "",
        "## Intervention Overview",
        "",
        "| intervention | mean delta binding | mean delta queried lp | mean max competitor delta | queried-minus-max-mean competitor |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in overview:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["intervention"]),
                    f"{float(row['mean_delta_binding_margin']):.4f}",
                    f"{float(row['mean_delta_queried_belief_logprob']):.4f}",
                    f"{float(row['mean_max_competitor_delta_logprob']):.4f}",
                    f"{float(row['mean_queried_minus_max_mean_competitor_delta']):.4f}",
                ]
            )
            + " |"
        )
    steer_source = overview_by_name.get("steer_source")
    steer_target = overview_by_name.get("steer_target")
    erase_belief = overview_by_name.get("erase_belief")
    erase_random = overview_by_name.get("erase_random")
    gates = []
    if steer_source:
        gates.append(
            {
                "gate": "steer_source_increases_binding",
                "passed": int(float(steer_source["mean_delta_binding_margin"]) > 0),
                "value": float(steer_source["mean_delta_binding_margin"]),
                "threshold": ">0",
            }
        )
    if steer_target:
        gates.append(
            {
                "gate": "steer_target_decreases_binding",
                "passed": int(float(steer_target["mean_delta_binding_margin"]) < 0),
                "value": float(steer_target["mean_delta_binding_margin"]),
                "threshold": "<0",
            }
        )
    if erase_belief:
        gates.append(
            {
                "gate": "erase_belief_changes_binding",
                "passed": int(abs(float(erase_belief["mean_delta_binding_margin"])) > 0.05),
                "value": float(erase_belief["mean_delta_binding_margin"]),
                "threshold": "|delta|>0.05",
            }
        )
    if erase_belief and erase_random:
        gates.append(
            {
                "gate": "belief_direction_beats_random_erasure",
                "passed": int(
                    abs(float(erase_belief["mean_delta_binding_margin"]))
                    > abs(float(erase_random["mean_delta_binding_margin"])) + 0.05
                ),
                "value": (
                    abs(float(erase_belief["mean_delta_binding_margin"]))
                    - abs(float(erase_random["mean_delta_binding_margin"]))
                ),
                "threshold": ">0.05",
            }
        )
    _write_csv(output_dir / "query_binding_steering_gates.csv", gates)
    _write_json(output_dir / "query_binding_steering_gates.json", {"gates": gates})
    lines.extend(
        [
            "",
            "## Gates",
            "",
            "| gate | passed | value | threshold |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for gate in gates:
        lines.append(
            f"| {gate['gate']} | {gate['passed']} | {float(gate['value']):.4f} | {gate['threshold']} |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            (
                "This is concept-direction intervention evidence at the query-binding "
                "site. It can upgrade the paper only if belief-direction interventions "
                "show typed selectivity over random-direction controls. It still does "
                "not by itself prove that task descriptions protect a portable "
                "story/query belief-binding representation."
            ),
            "",
        ]
    )
    (output_dir / "query_binding_steering_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run typed erasure/steering along the query-binding belief probe direction."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--classification-train-jsonl", required=True)
    parser.add_argument("--classification-test-jsonl", required=True)
    parser.add_argument("--hard-application-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, default=-4)
    parser.add_argument("--readout-key", default="query_binding")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--refresh-token-positions", action="store_true")
    parser.add_argument("--pressure-types", default="object_decoy")
    parser.add_argument("--info-levels", default="L1,L3,L3-mis-reality")
    parser.add_argument("--lengths", default="1024,2048")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--max-train-per-label", type=int, default=None)
    parser.add_argument("--max-test-per-label", type=int, default=None)
    parser.add_argument("--max-hard", type=int, default=None)
    parser.add_argument("--max-hard-per-cell", type=int, default=None)
    parser.add_argument(
        "--interventions",
        default="erase_belief,steer_source,steer_target,erase_random,steer_random",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--random-direction-seed", type=int, default=None)
    parser.add_argument(
        "--random-direction-seeds",
        default=None,
        help=(
            "Comma-separated random direction seeds. When more than one seed is "
            "provided, erase_random/steer_random interventions are expanded to "
            "erase_random_seed*/steer_random_seed* labels."
        ),
    )
    parser.add_argument("--progress-every", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, device = _load_model_and_tokenizer(args.model, args.device, args.dtype)
    manifest = _read_manifest(args.manifest)
    train_rows = _limit_rows(
        _limit_rows_per_label(
            _rows_with_labels(args.classification_train_jsonl, manifest),
            args.max_train_per_label,
        ),
        args.max_train,
    )
    test_rows = _limit_rows(
        _limit_rows_per_label(
            _rows_with_labels(args.classification_test_jsonl, manifest),
            args.max_test_per_label,
        ),
        args.max_test,
    )
    hard_rows = _filter_hard_rows(
        _read_jsonl(args.hard_application_jsonl),
        pressure_types=_csv_values(args.pressure_types),
        info_levels=_csv_values(args.info_levels),
        lengths=_csv_ints(args.lengths),
        max_rows=args.max_hard,
        max_per_cell=args.max_hard_per_cell,
    )
    train_features = _extract_probe_features(
        train_rows,
        model,
        tokenizer,
        device,
        layer=args.layer,
        readout_key=args.readout_key,
        batch_size=args.batch_size,
        refresh_token_positions=args.refresh_token_positions,
        progress_prefix="train",
    )
    test_features = _extract_probe_features(
        test_rows,
        model,
        tokenizer,
        device,
        layer=args.layer,
        readout_key=args.readout_key,
        batch_size=args.batch_size,
        refresh_token_positions=args.refresh_token_positions,
        progress_prefix="test",
    )
    random_direction_seed = (
        args.random_direction_seed
        if args.random_direction_seed is not None
        else args.seed + 100000
    )
    random_direction_seeds = _csv_optional_ints(args.random_direction_seeds) or [
        random_direction_seed
    ]
    direction_info = _train_direction(
        train_features,
        _labels(train_rows),
        test_features,
        _labels(test_rows),
        seed=args.seed,
        random_direction_seeds=random_direction_seeds,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    probe_metrics = {
        "model": args.model,
        "layer": args.layer,
        "readout_key": args.readout_key,
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_hard": len(hard_rows),
        "alpha": args.alpha,
        "interventions": args.interventions,
        "seed": args.seed,
        "random_direction_seed": random_direction_seeds[0],
        "random_direction_seeds": random_direction_seeds,
        "probe": direction_info["metrics"],
        "shuffled_label_control": direction_info["shuffled_metrics"],
        "test_accuracy_minus_shuffled": direction_info["selectivity"],
        "projected_std": float(direction_info["projected_std"].item()),
        "direction_unit_sha256": _tensor_sha256(direction_info["unit"]),
        "random_direction_unit_sha256": _tensor_sha256(direction_info["random_unit"]),
        "random_direction_unit_sha256_by_seed": {
            seed: _tensor_sha256(direction_info["random_units"][str(seed)])
            for seed in random_direction_seeds
        },
    }
    _write_json(output_dir / "query_binding_probe_direction_metrics.json", probe_metrics)
    requested_interventions = [name for name in args.interventions.split(",") if name]
    interventions = []
    for intervention in requested_interventions:
        if intervention in {"erase_random", "steer_random"} and len(random_direction_seeds) > 1:
            interventions.extend(
                f"{intervention}_seed{random_direction_seed}"
                for random_direction_seed in random_direction_seeds
            )
        else:
            interventions.append(intervention)
    rows = _score_rows(
        hard_rows,
        model,
        tokenizer,
        device,
        layer=args.layer,
        readout_key=args.readout_key,
        direction_info=direction_info,
        interventions=interventions,
        alpha=args.alpha,
        progress_every=args.progress_every,
    )
    summary = _summary(rows)
    overview = _intervention_overview(summary)
    _write_csv(output_dir / "query_binding_steering_effects.csv", rows)
    _write_csv(output_dir / "query_binding_steering_summary.csv", summary)
    _write_csv(output_dir / "query_binding_steering_overview.csv", overview)
    _write_report(output_dir, args, direction_info, hard_rows, overview)
    print(f"wrote query-binding steering outputs to {output_dir}")


if __name__ == "__main__":
    main()
