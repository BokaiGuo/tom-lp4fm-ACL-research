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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import Item, read_jsonl, token_positions_for


SURFACE_GROUPS = {
    "initial_belief_binding": (
        "story_queried_agent_initial",
        "story_object_name_initial",
        "story_source_initial",
    ),
    "move_reality_binding": (
        "story_mover_agent",
        "story_object_name_move",
        "story_source_move",
        "story_target_move",
    ),
    "query_binding": ("query_queried_agent", "query_object_name"),
    "story_object_name_all": ("story_object_name_all",),
    "story_location_all": ("story_source_all", "story_target_all"),
    "story_queried_agent_all": ("story_queried_agent_all",),
    "distractor_object_binding": (
        "story_object_distractor_initial",
        "story_distractor_source_initial",
        "story_object_distractor_move",
        "story_distractor_target_move",
    ),
}


def _read_manifest(path: str | Path) -> dict[str, dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {row["stimulus_id"]: row for row in reader}


def _rows_with_labels(
    jsonl_path: str | Path,
    manifest: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    rows = read_jsonl(jsonl_path)
    out: list[dict[str, Any]] = []
    for row in rows:
        meta = manifest.get(row["stimulus_id"])
        if meta is None:
            raise ValueError(f"{row['stimulus_id']} is missing from manifest.")
        merged = {**row, "_probe_manifest": meta}
        merged["_belief_binary_label"] = int(meta["belief_binary_label"])
        out.append(merged)
    return out


def _limit_rows(
    rows: list[dict[str, Any]],
    max_items: int | None,
) -> list[dict[str, Any]]:
    if max_items is None:
        return rows
    return rows[:max_items]


def _limit_rows_per_label(
    rows: list[dict[str, Any]],
    max_per_label: int | None,
) -> list[dict[str, Any]]:
    if max_per_label is None:
        return rows
    counts: dict[int, int] = defaultdict(int)
    kept = []
    for row in rows:
        label = int(row["_belief_binary_label"])
        if counts[label] >= max_per_label:
            continue
        kept.append(row)
        counts[label] += 1
    return kept


def _limit_hard_rows_per_cell(
    rows: list[dict[str, Any]],
    max_per_cell: int | None,
) -> list[dict[str, Any]]:
    if max_per_cell is None:
        return rows
    counts: dict[tuple[str, str, int], int] = defaultdict(int)
    kept = []
    for row in rows:
        key = (
            str(row["pressure_type"]),
            str(row["info_level"]),
            int(row["context_target_tokens"]),
        )
        if counts[key] >= max_per_cell:
            continue
        kept.append(row)
        counts[key] += 1
    return kept


def _stable_noise(key: str, dim: int) -> list[float]:
    values: list[float] = []
    counter = 0
    while len(values) < dim:
        digest = hashlib.sha256(f"{key}:{counter}".encode("utf-8")).digest()
        for byte in digest:
            values.append((byte / 255.0) * 2.0 - 1.0)
            if len(values) == dim:
                break
        counter += 1
    return values


def _mock_features(rows: list[dict[str, Any]], dim: int, seed: int) -> Any:
    import torch

    features = []
    for row in rows:
        label = int(row["_belief_binary_label"])
        signed = 1.0 if label == 0 else -1.0
        noise = _stable_noise(f"{seed}:{row['stimulus_id']}", dim)
        vector = [0.15 * value for value in noise]
        vector[0] = signed + 0.05 * noise[0]
        vector[1] = (0.5 if row["info_level"] == "L3" else -0.1) + 0.05 * noise[1]
        vector[2] = (
            0.4 if row.get("pressure_type") in {"object_decoy", "role_object_decoy"} else 0.0
        ) + 0.05 * noise[2]
        features.append(vector)
    return torch.tensor(features, dtype=torch.float32)


def _item_from_row(row: dict[str, Any]) -> Item:
    return Item(
        item_id=str(row["item_id"]),
        split=str(row.get("split", "test")),
        item_type=str(row["item_type"]),
        pressure_type=str(row.get("pressure_type", "")),
        pressure_level=str(row.get("pressure_level", "")),
        agent_queried=str(row["agent_queried"]),
        agent_other=str(row["agent_other"]),
        object_name=str(row["object_name"]),
        source=str(row["source"]),
        target=str(row["target"]),
        belief_answer=str(row["belief_answer"]),
        reality_answer=str(row["reality_answer"]),
        foil_answer=str(row.get("foil_answer", row["reality_answer"])),
        target_block=str(row["target_block"]),
        query_target_kind=str(row.get("query_target_kind", "queried_belief")),
        agent_decoy=str(row.get("agent_decoy", "")),
        object_distractor=str(row.get("object_distractor", "")),
        distractor_source=str(row.get("distractor_source", "")),
        distractor_target=str(row.get("distractor_target", "")),
        other_agent_answer=str(row.get("other_agent_answer", "")),
        other_agent_kind=str(row.get("other_agent_kind", "")),
        distractor_answer=str(row.get("distractor_answer", "")),
        distractor_kind=str(row.get("distractor_kind", "")),
        correct_binding_key=str(row.get("correct_binding_key", "queried_belief")),
        typed_expected_error=str(row.get("typed_expected_error", "")),
        transformation_type=str(row.get("transformation_type", "")),
        invariant_factors_json=str(row.get("invariant_factors_json", "[]")),
        transformed_factors_json=str(row.get("transformed_factors_json", "[]")),
        story_event_manifest_json=str(row.get("story_event_manifest_json", "{}")),
    )


def _refresh_row_token_positions(row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    refreshed = dict(row)
    refreshed["token_positions_json"] = token_positions_for(
        prompt=str(row["prompt"]),
        item=_item_from_row(row),
        tokenizer=tokenizer,
    )
    return refreshed


def _token_count_from_row(row: dict[str, Any], field: str, default: int) -> int:
    value = row.get(field)
    if value in ("", None):
        return default
    return int(value)


def _marker_positions(row: dict[str, Any], key: str) -> list[int]:
    positions = json.loads(row["token_positions_json"])
    if key not in positions:
        raise ValueError(
            f"{row['stimulus_id']} has no token position for readout {key!r}."
        )
    marker = positions[key]
    if "token_prefix_lens" in marker:
        values = [int(value) for value in marker["token_prefix_lens"]]
    else:
        values = [int(marker["token_prefix_len"])]
    if not values or any(value < 0 for value in values):
        raise ValueError(f"{row['stimulus_id']} readout {key!r} was not found.")
    return values


def _resolve_readout_indices(
    row: dict[str, Any],
    attention_length: int,
    sequence_length: int,
    readout_key: str,
) -> list[int]:
    if readout_key == "final_token":
        return [sequence_length - 1]
    pad_len = sequence_length - attention_length
    if readout_key == "description_first":
        return [pad_len]
    if readout_key == "description_last":
        description_tokens = _token_count_from_row(row, "description_token_count", 1)
        return [max(pad_len, min(sequence_length - 1, pad_len + description_tokens - 1))]
    if readout_key == "random_token":
        digest = hashlib.sha256(str(row["stimulus_id"]).encode("utf-8")).digest()
        value = int.from_bytes(digest[:4], "big")
        token_index = value % max(1, attention_length - 1)
        return [pad_len + token_index]
    marker_keys = SURFACE_GROUPS.get(readout_key, (readout_key,))
    indices = []
    for marker_key in marker_keys:
        for token_prefix_len in _marker_positions(row, marker_key):
            index = pad_len + token_prefix_len
            if index < 0 or index >= sequence_length:
                raise ValueError(
                    f"{row['stimulus_id']} readout index {index} is outside "
                    f"sequence length {sequence_length}."
                )
            indices.append(index)
    return sorted(set(indices))


def _decoder_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("Could not locate decoder layers on this model.")


def _backbone_model(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer
    return model


def _layer_index(layer: int, n_layers: int) -> int:
    return layer if layer >= 0 else n_layers + layer


def _model_features(
    rows: list[dict[str, Any]],
    model_name_or_path: str,
    layer: int,
    readout_key: str,
    batch_size: int,
    device: str,
    dtype: str,
    refresh_token_positions: bool,
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_map = {
        "auto": None,
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in dtype_map:
        raise ValueError("dtype must be one of: auto, float32, float16, bfloat16")
    torch_dtype = dtype_map[dtype]

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if refresh_token_positions:
        rows = [_refresh_row_token_positions(row, tokenizer) for row in rows]
    kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
    model.to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_idx = _layer_index(layer, len(layers))
    if layer_idx < 0 or layer_idx >= len(layers):
        raise ValueError(f"Layer {layer} resolves to invalid index {layer_idx}.")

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

        handle = layers[layer_idx].register_forward_hook(capture_hook)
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
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return torch.stack(features, dim=0)


def _labels(rows: list[dict[str, Any]]) -> Any:
    import torch

    return torch.tensor(
        [int(row["_belief_binary_label"]) for row in rows], dtype=torch.long
    )


def _standardize(train_features: Any, *others: Any) -> tuple[Any, ...]:
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True).clamp_min(1e-6)
    return tuple((features - mean) / std for features in (train_features, *others))


def _train_linear_probe(
    train_features: Any,
    train_labels: Any,
    test_features: Any,
    test_labels: Any,
    seed: int,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> tuple[Any, dict[str, float]]:
    import torch

    torch.manual_seed(seed)
    model = torch.nn.Linear(train_features.shape[1], 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_features)
        loss = loss_fn(logits, train_labels)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        train_logits = model(train_features)
        test_logits = model(test_features)
        train_acc = (train_logits.argmax(dim=1) == train_labels).float().mean().item()
        test_acc = (test_logits.argmax(dim=1) == test_labels).float().mean().item()
        final_loss = loss_fn(train_logits, train_labels).item()
    return model, {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_loss": final_loss,
    }


def _write_csv(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No rows to write.")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _hard_margin_rows(
    hard_rows: list[dict[str, Any]],
    hard_features: Any,
    probe: Any,
    probe_name: str,
) -> list[dict[str, Any]]:
    import torch

    with torch.no_grad():
        logits = probe(hard_features)
        probs = torch.softmax(logits, dim=1)
        source_margin = logits[:, 0] - logits[:, 1]
    rows = []
    for index, row in enumerate(hard_rows):
        rows.append(
            {
                "probe": probe_name,
                "stimulus_id": row["stimulus_id"],
                "item_id": row["item_id"],
                "pressure_type": row["pressure_type"],
                "info_level": row["info_level"],
                "context_target_tokens": row["context_target_tokens"],
                "belief_role_label": row["_probe_manifest"]["belief_role_label"],
                "source_logit": logits[index, 0].item(),
                "target_logit": logits[index, 1].item(),
                "source_probability": probs[index, 0].item(),
                "target_probability": probs[index, 1].item(),
                "source_minus_target_margin": source_margin[index].item(),
                "instruction_target_kind": row["instruction_target_kind"],
                "transformation_type": row["transformation_type"],
            }
        )
    return rows


def _summarize_hard_margins(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["probe"]),
                str(row["pressure_type"]),
                str(row["info_level"]),
                str(row["context_target_tokens"]),
            )
        ].append(row)
    summary = []
    for key, group in sorted(grouped.items()):
        margins = [float(row["source_minus_target_margin"]) for row in group]
        probs = [float(row["source_probability"]) for row in group]
        mean_margin = sum(margins) / len(margins)
        mean_prob = sum(probs) / len(probs)
        se_margin = ""
        if len(margins) > 1:
            var = sum((value - mean_margin) ** 2 for value in margins) / (len(margins) - 1)
            se_margin = math.sqrt(var) / math.sqrt(len(margins))
        probe, pressure, info, length = key
        summary.append(
            {
                "probe": probe,
                "pressure_type": pressure,
                "info_level": info,
                "context_target_tokens": length,
                "n": len(group),
                "mean_source_minus_target_margin": mean_margin,
                "se_source_minus_target_margin": se_margin,
                "mean_source_probability": mean_prob,
            }
        )
    return summary


def _write_report(
    path: Path,
    args: argparse.Namespace,
    metrics: dict[str, Any],
    selectivity_path: Path,
    hard_summary_path: Path,
) -> None:
    mode = "mock" if args.mock else "hidden-state"
    smoke_limited = any(
        value is not None
        for value in (
            args.max_train,
            args.max_test,
            args.max_hard,
            args.max_train_per_label,
            args.max_test_per_label,
            args.max_hard_per_cell,
        )
    )
    lines = [
        "# Role-Coded Probe Run Report",
        "",
        f"- Mode: `{mode}`",
        f"- Model: `{args.model or ''}`",
        f"- Layer: `{args.layer}`",
        f"- Readout key: `{args.readout_key}`",
        f"- Refreshed token positions: `{bool(args.refresh_token_positions)}`",
        f"- Smoke-limited: `{smoke_limited}`",
        f"- Selectivity CSV: `{selectivity_path}`",
        f"- Hard margin summary CSV: `{hard_summary_path}`",
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps(metrics, indent=2, sort_keys=True),
        "```",
        "",
        "## Claim Boundary",
        "",
    ]
    if args.mock:
        lines.extend(
            [
                "This is a code-path smoke test only. It validates training, shuffled-label "
                "control, and hard-row margin output formats; it is not mechanism evidence.",
            ]
        )
    elif smoke_limited:
        lines.extend(
            [
                "This is a real hidden-state engineering smoke test with limited rows. "
                "It validates model extraction, readout indexing, probe training, "
                "shuffled-label output, and hard-row margin output; it is not "
                "paper-scale mechanism evidence.",
            ]
        )
    else:
        lines.extend(
            [
                "This is probe evidence, not causal patching evidence. A representation "
                "claim still requires selectivity over shuffled labels and lexical controls, "
                "plus same-length patching on policy-promoted rows.",
            ]
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a role-coded source-vs-target belief probe and apply it to hard rows."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--classification-train-jsonl", required=True)
    parser.add_argument("--classification-test-jsonl", required=True)
    parser.add_argument("--hard-application-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mock-feature-dim", type=int, default=64)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument(
        "--readout-key",
        default="final_token",
        help=(
            "final_token, description_first/last, a token_positions_json key, "
            "or a pooled group such as initial_belief_binding/query_binding."
        ),
    )
    parser.add_argument(
        "--refresh-token-positions",
        action="store_true",
        help=(
            "Recompute token_positions_json with the active tokenizer before "
            "hidden-state extraction. Use this for story/query readout keys on "
            "older generated stimuli."
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--max-hard", type=int, default=None)
    parser.add_argument(
        "--max-train-per-label",
        type=int,
        default=None,
        help="Balanced smoke limit for classification train rows.",
    )
    parser.add_argument(
        "--max-test-per-label",
        type=int,
        default=None,
        help="Balanced smoke limit for classification test rows.",
    )
    parser.add_argument(
        "--max-hard-per-cell",
        type=int,
        default=None,
        help="Smoke limit per pressure_type/info_level/context length cell.",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=83)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.mock and not args.model:
        raise SystemExit("--model is required unless --mock is set.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
    hard_rows = _limit_rows(
        _limit_hard_rows_per_cell(
            _rows_with_labels(args.hard_application_jsonl, manifest),
            args.max_hard_per_cell,
        ),
        args.max_hard,
    )

    if args.mock:
        train_features = _mock_features(train_rows, args.mock_feature_dim, args.seed)
        test_features = _mock_features(test_rows, args.mock_feature_dim, args.seed)
        hard_features = _mock_features(hard_rows, args.mock_feature_dim, args.seed)
    else:
        all_rows = [*train_rows, *test_rows, *hard_rows]
        all_features = _model_features(
            all_rows,
            model_name_or_path=args.model,
            layer=args.layer,
            readout_key=args.readout_key,
            batch_size=args.batch_size,
            device=args.device,
            dtype=args.dtype,
            refresh_token_positions=args.refresh_token_positions,
        )
        train_end = len(train_rows)
        test_end = train_end + len(test_rows)
        train_features = all_features[:train_end]
        test_features = all_features[train_end:test_end]
        hard_features = all_features[test_end:]

    train_features, test_features, hard_features = _standardize(
        train_features, test_features, hard_features
    )
    train_labels = _labels(train_rows)
    test_labels = _labels(test_rows)

    probe, probe_metrics = _train_linear_probe(
        train_features,
        train_labels,
        test_features,
        test_labels,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    random.seed(args.seed)
    shuffled_labels_list = train_labels.tolist()
    random.shuffle(shuffled_labels_list)
    import torch

    shuffled_labels = torch.tensor(shuffled_labels_list, dtype=torch.long)
    shuffled_probe, shuffled_metrics = _train_linear_probe(
        train_features,
        shuffled_labels,
        test_features,
        test_labels,
        seed=args.seed + 1,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    selectivity = probe_metrics["test_accuracy"] - shuffled_metrics["test_accuracy"]
    metrics = {
        "mode": "mock" if args.mock else "hidden_state",
        "model": args.model or "mock",
        "layer": args.layer,
        "readout_key": args.readout_key,
        "refresh_token_positions": bool(args.refresh_token_positions),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_hard": len(hard_rows),
        "probe": probe_metrics,
        "shuffled_label_control": shuffled_metrics,
        "test_accuracy_minus_shuffled": selectivity,
    }
    metrics_path = output_dir / "probe_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    selectivity_path = output_dir / "probe_selectivity.csv"
    _write_csv(
        [
            {
                "mode": metrics["mode"],
                "model": metrics["model"],
                "layer": args.layer,
                "readout_key": args.readout_key,
                "refresh_token_positions": int(bool(args.refresh_token_positions)),
                "n_train": len(train_rows),
                "n_test": len(test_rows),
                "probe_train_accuracy": probe_metrics["train_accuracy"],
                "probe_test_accuracy": probe_metrics["test_accuracy"],
                "shuffled_train_accuracy": shuffled_metrics["train_accuracy"],
                "shuffled_test_accuracy": shuffled_metrics["test_accuracy"],
                "test_accuracy_minus_shuffled": selectivity,
            }
        ],
        selectivity_path,
    )
    hard_margin_rows = [
        *_hard_margin_rows(hard_rows, hard_features, probe, "role_coded_probe"),
        *_hard_margin_rows(
            hard_rows, hard_features, shuffled_probe, "shuffled_label_control"
        ),
    ]
    hard_margins_path = output_dir / "hard_probe_margins.csv"
    hard_summary_path = output_dir / "hard_probe_margin_summary.csv"
    _write_csv(hard_margin_rows, hard_margins_path)
    _write_csv(_summarize_hard_margins(hard_margin_rows), hard_summary_path)
    _write_report(
        output_dir / "role_coded_probe_report.md",
        args,
        metrics,
        selectivity_path,
        hard_summary_path,
    )
    print(f"wrote metrics to {metrics_path}")
    print(f"wrote selectivity to {selectivity_path}")
    print(f"wrote hard margins to {hard_margins_path}")
    print(f"wrote hard margin summary to {hard_summary_path}")
    print(
        "probe test accuracy:",
        f"{probe_metrics['test_accuracy']:.3f}",
        "shuffled:",
        f"{shuffled_metrics['test_accuracy']:.3f}",
        "delta:",
        f"{selectivity:.3f}",
    )


if __name__ == "__main__":
    main()
