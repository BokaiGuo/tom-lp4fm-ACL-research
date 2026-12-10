#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_role_coded_probe import (  # noqa: E402
    _backbone_model,
    _decoder_layers,
    _hard_margin_rows,
    _labels,
    _layer_index,
    _limit_hard_rows_per_cell,
    _limit_rows,
    _limit_rows_per_label,
    _mock_features,
    _read_manifest,
    _refresh_row_token_positions,
    _resolve_readout_indices,
    _rows_with_labels,
    _standardize,
    _summarize_hard_margins,
    _train_linear_probe,
    _write_csv,
)


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _csv_ints(value: str) -> list[int]:
    return [int(part) for part in _csv_values(value)]


def _safe_name(value: str) -> str:
    return (
        value.replace("-", "m")
        .replace("+", "p")
        .replace("/", "_")
        .replace(" ", "_")
    )


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_report(
    path: Path,
    args: argparse.Namespace,
    summary_path: Path,
    n_train: int,
    n_test: int,
    n_hard: int,
) -> None:
    lines = [
        "# Fast Probe Site Grid Report",
        "",
        f"- Summary CSV: `{summary_path}`",
        f"- Model: `{args.model or 'mock'}`",
        f"- Layers: `{args.layers}`",
        f"- Readout keys: `{args.readout_keys}`",
        f"- Train rows: `{n_train}`",
        f"- Test rows: `{n_test}`",
        f"- Hard rows: `{n_hard}`",
        f"- Mock: `{bool(args.mock)}`",
        f"- Refreshed token positions: `{bool(args.refresh_token_positions)}`",
        "",
        "## Claim Boundary",
        "",
        (
            "This grid is probe evidence only. Final-token probes are late "
            "answer/output-state diagnostics; story/query probes are candidates "
            "for local belief-binding readability, but causal claims still "
            "require typed intervention evidence."
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_summary(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No summary rows to write for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _feature_grid_mock(
    rows: list[dict[str, Any]],
    layers: list[int],
    readout_keys: list[str],
    dim: int,
    seed: int,
) -> dict[tuple[int, str], Any]:
    features = _mock_features(rows, dim, seed)
    return {(layer, key): features.clone() for layer in layers for key in readout_keys}


def _feature_grid_model(
    rows: list[dict[str, Any]],
    model_name_or_path: str,
    layers: list[int],
    readout_keys: list[str],
    batch_size: int,
    device: str,
    dtype: str,
    refresh_token_positions: bool,
    progress_every: int,
) -> dict[tuple[int, str], Any]:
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

    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_indices: dict[int, int] = {}
    for layer in layers:
        layer_idx = _layer_index(layer, len(decoder_layers))
        if layer_idx < 0 or layer_idx >= len(decoder_layers):
            raise ValueError(f"Layer {layer} resolves to invalid index {layer_idx}.")
        layer_indices[layer] = layer_idx

    features: dict[tuple[int, str], list[Any]] = {
        (layer, readout_key): [] for layer in layers for readout_key in readout_keys
    }
    n_rows = len(rows)
    for start in range(0, n_rows, batch_size):
        batch = rows[start : start + batch_size]
        encoded = tokenizer(
            [row["prompt"] for row in batch],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        captured: dict[int, Any] = {}
        handles = []

        def make_hook(layer: int):
            def capture_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                captured[layer] = hidden.detach().float().cpu()

            return capture_hook

        for layer, layer_idx in layer_indices.items():
            handles.append(decoder_layers[layer_idx].register_forward_hook(make_hook(layer)))
        with torch.inference_mode():
            backbone(**encoded, output_hidden_states=False, use_cache=False)
        for handle in handles:
            handle.remove()
        missing = [layer for layer in layers if layer not in captured]
        if missing:
            raise RuntimeError(f"Layer activations were not captured: {missing}")

        attention = encoded["attention_mask"].detach().cpu()
        for batch_index, row in enumerate(batch):
            attention_length = int(attention[batch_index].sum().item())
            sequence_length = next(iter(captured.values())).shape[1]
            indices_by_key = {
                readout_key: _resolve_readout_indices(
                    row=row,
                    attention_length=attention_length,
                    sequence_length=sequence_length,
                    readout_key=readout_key,
                )
                for readout_key in readout_keys
            }
            for layer in layers:
                selected = captured[layer]
                for readout_key, indices in indices_by_key.items():
                    pooled = selected[batch_index, indices, :].mean(dim=0)
                    features[(layer, readout_key)].append(pooled)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        done = min(start + batch_size, n_rows)
        if progress_every > 0 and (done == n_rows or done % progress_every == 0):
            print(f"extracted {done}/{n_rows} rows", flush=True)
    return {key: torch.stack(value, dim=0) for key, value in features.items()}


def _run_cell(
    args: argparse.Namespace,
    output_dir: Path,
    layer: int,
    readout_key: str,
    all_features: Any,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    hard_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    import torch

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
    cell_dir = output_dir / f"layer_{_safe_name(str(layer))}__{_safe_name(readout_key)}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "mode": "mock" if args.mock else "hidden_state",
        "model": args.model or "mock",
        "layer": layer,
        "readout_key": readout_key,
        "refresh_token_positions": bool(args.refresh_token_positions),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_hard": len(hard_rows),
        "probe": probe_metrics,
        "shuffled_label_control": shuffled_metrics,
        "test_accuracy_minus_shuffled": selectivity,
    }
    _write_json(cell_dir / "probe_metrics.json", metrics)
    _write_csv(
        [
            {
                "mode": metrics["mode"],
                "model": metrics["model"],
                "layer": layer,
                "readout_key": readout_key,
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
        cell_dir / "probe_selectivity.csv",
    )
    hard_margin_rows = [
        *_hard_margin_rows(hard_rows, hard_features, probe, "role_coded_probe"),
        *_hard_margin_rows(
            hard_rows, hard_features, shuffled_probe, "shuffled_label_control"
        ),
    ]
    _write_csv(hard_margin_rows, cell_dir / "hard_probe_margins.csv")
    _write_csv(
        _summarize_hard_margins(hard_margin_rows),
        cell_dir / "hard_probe_margin_summary.csv",
    )
    return {
        "layer": layer,
        "readout_key": readout_key,
        "output_dir": str(cell_dir),
        "returncode": 0,
        "mode": metrics["mode"],
        "model": metrics["model"],
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_hard": len(hard_rows),
        "probe_train_accuracy": probe_metrics["train_accuracy"],
        "probe_test_accuracy": probe_metrics["test_accuracy"],
        "shuffled_train_accuracy": shuffled_metrics["train_accuracy"],
        "shuffled_test_accuracy": shuffled_metrics["test_accuracy"],
        "test_accuracy_minus_shuffled": selectivity,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a layer/readout probe grid with one model load and one forward "
            "pass per row."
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
    parser.add_argument("--layers", default="-1,-2,-4,-8,8,12,16,20")
    parser.add_argument(
        "--readout-keys",
        default=(
            "final_token,description_last,initial_belief_binding,"
            "move_reality_binding,query_binding"
        ),
    )
    parser.add_argument("--refresh-token-positions", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--max-hard", type=int, default=None)
    parser.add_argument("--max-train-per-label", type=int, default=None)
    parser.add_argument("--max-test-per-label", type=int, default=None)
    parser.add_argument("--max-hard-per-cell", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.mock and not args.model:
        raise SystemExit("--model is required unless --mock is set.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = _csv_ints(args.layers)
    readout_keys = _csv_values(args.readout_keys)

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
    all_rows = [*train_rows, *test_rows, *hard_rows]
    if args.mock:
        feature_grid = _feature_grid_mock(
            all_rows,
            layers=layers,
            readout_keys=readout_keys,
            dim=args.mock_feature_dim,
            seed=args.seed,
        )
    else:
        feature_grid = _feature_grid_model(
            all_rows,
            model_name_or_path=args.model,
            layers=layers,
            readout_keys=readout_keys,
            batch_size=args.batch_size,
            device=args.device,
            dtype=args.dtype,
            refresh_token_positions=args.refresh_token_positions,
            progress_every=args.progress_every,
        )

    summary_rows = []
    for layer in layers:
        for readout_key in readout_keys:
            print(f"training probe layer={layer} readout={readout_key}", flush=True)
            summary_rows.append(
                _run_cell(
                    args=args,
                    output_dir=output_dir,
                    layer=layer,
                    readout_key=readout_key,
                    all_features=feature_grid[(layer, readout_key)],
                    train_rows=train_rows,
                    test_rows=test_rows,
                    hard_rows=hard_rows,
                )
            )
    summary_path = output_dir / "probe_grid_summary.csv"
    _write_summary(summary_path, summary_rows)
    _write_report(
        output_dir / "probe_site_grid_fast_report.md",
        args=args,
        summary_path=summary_path,
        n_train=len(train_rows),
        n_test=len(test_rows),
        n_hard=len(hard_rows),
    )
    print(f"wrote fast probe grid summary to {summary_path}")


if __name__ == "__main__":
    main()
