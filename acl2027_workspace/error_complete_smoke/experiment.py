#!/usr/bin/env python3
"""Real-data, fail-closed error-complete neuron intervention smoke test.

The experiment uses a single frozen behavioral cell, reproduces the archived
complete-sequence scores, extracts native post-gating MLP activations, selects
neurons on world-disjoint discovery rows, and evaluates ablation against
same-layer random controls on held-out worlds.

This is an implementation/feasibility test. It is not confirmatory evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


KINDS = ("queried_belief", "reality", "other_agent", "object_distractor")
INTERVENTION_SCOPES = (
    "query_only",
    "continuation_only",
    "query_plus_continuation",
)
DEFAULT_MODEL = "runs/stage65_llama32_3b_cross_family_20260930/model"
DEFAULT_SCORES = (
    "runs/coling2027_fresh_bridge_replication_20261009/"
    "llama32_3b_bf16_complete_sequence_scores.csv"
)
DISCOVERY_WORLDS = frozenset(f"stage58-crossed-{i:05d}" for i in range(20, 30))
TEST_WORLDS = frozenset(f"stage58-crossed-{i:05d}" for i in range(30, 40))


@dataclass(frozen=True)
class SelectedRow:
    split: str
    outcome: str
    row: dict[str, str]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pairwise_pass(row: Mapping[str, str]) -> bool:
    return float(row["belief_logprob"]) > float(row["reality_logprob"])


def outcome_class(row: Mapping[str, str]) -> str | None:
    winner = row["predicted_source_kind"]
    if winner == "queried_belief":
        return "correct"
    if pairwise_pass(row):
        return "hidden_failure"
    return None


def select_rows(
    rows: Sequence[dict[str, str]],
    per_class: int,
    seed: int,
) -> list[SelectedRow]:
    """Select one fixed behavioral cell with disjoint discovery/test worlds."""
    cell = [
        row
        for row in rows
        if row["pressure_type"] == "role_decoy"
        and row["context_target_tokens"] == "1024"
        and row["linguistic_axis"] == "description_order"
        and row["linguistic_arm"] == "role_first"
    ]
    if len(cell) != 20:
        raise ValueError(f"Expected 20 rows in frozen cell, found {len(cell)}")

    rng = random.Random(seed)
    selected: list[SelectedRow] = []
    for split, worlds in (("discovery", DISCOVERY_WORLDS), ("test", TEST_WORLDS)):
        for label in ("hidden_failure", "correct"):
            candidates = [
                row
                for row in cell
                if row["crossed_item_id"] in worlds and outcome_class(row) == label
            ]
            rng.shuffle(candidates)
            if len(candidates) < per_class:
                raise ValueError(
                    f"{split}/{label}: need {per_class} rows, found {len(candidates)}"
                )
            selected.extend(
                SelectedRow(split=split, outcome=label, row=row)
                for row in candidates[:per_class]
            )

    discovery_worlds = {
        item.row["crossed_item_id"] for item in selected if item.split == "discovery"
    }
    test_worlds = {
        item.row["crossed_item_id"] for item in selected if item.split == "test"
    }
    if discovery_worlds & test_worlds:
        raise AssertionError("Discovery and test worlds overlap")
    if len(discovery_worlds) != 2 * per_class or len(test_worlds) != 2 * per_class:
        raise AssertionError("Each selected row must come from a distinct world")
    return selected


def model_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise TypeError(f"Unsupported architecture: {type(model).__name__}")


def mlp_neuron_module(model: Any, layer: int) -> Any:
    block = model_layers(model)[layer]
    if not hasattr(block, "mlp") or not hasattr(block.mlp, "down_proj"):
        raise TypeError(f"Layer {layer} has no SwiGLU-style mlp.down_proj")
    return block.mlp.down_proj


def candidate_ids(tokenizer: Any, row: Mapping[str, str]) -> dict[str, list[int]]:
    """Tokenize candidates at the actual prompt/continuation boundary.

    Some tokenizers (notably Phi's SentencePiece tokenizer) emit a standalone
    whitespace token when ``" " + candidate`` is encoded in isolation.  That
    token is absent when the same candidate follows the frozen prompt.  Score
    the joint string and fail closed if appending a candidate retokenizes the
    prompt prefix.
    """
    candidates = json.loads(row["candidate_answers_json"])
    prompt = str(row["prompt"])
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    ids: dict[str, list[int]] = {}
    for kind in KINDS:
        joint_ids = tokenizer.encode(
            prompt + " " + str(candidates[kind]), add_special_tokens=False
        )
        if joint_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"Candidate boundary retokenizes frozen prompt for "
                f"{row['stimulus_id']}/{kind}"
            )
        ids[kind] = joint_ids[len(prompt_ids) :]
    lengths = {len(value) for value in ids.values()}
    if len(lengths) != 1:
        raise ValueError(f"Unmatched candidate lengths for {row['stimulus_id']}: {ids}")
    if next(iter(lengths)) < 1:
        raise ValueError(f"Empty candidate for {row['stimulus_id']}")
    return ids


def _forward_last_logits(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    keep: int,
) -> torch.Tensor:
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        logits_to_keep=keep,
        use_cache=False,
    )
    if output.logits.shape[1] != keep:
        raise RuntimeError(
            f"Model ignored logits_to_keep={keep}: {tuple(output.logits.shape)}"
        )
    return output.logits


def query_token_position(
    sequence_length: int,
    candidate_token_count: int,
) -> int:
    """Return the final query-token position in a scored sequence."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    if candidate_token_count < 1:
        raise ValueError("candidate_token_count must be positive")
    if sequence_length < candidate_token_count + 1:
        raise ValueError(
            "Sequence must contain a query token before the candidate: "
            f"length={sequence_length}, candidate_tokens={candidate_token_count}"
        )
    return sequence_length - candidate_token_count - 1


def candidate_scoring_inputs(
    tokenizer: Any,
    device: torch.device,
    row: Mapping[str, str],
) -> tuple[dict[str, list[int]], int, torch.Tensor, torch.Tensor]:
    """Build the exact four-row batch consumed by candidate scoring."""
    answer_ids = candidate_ids(tokenizer, row)
    count = len(next(iter(answer_ids.values())))
    prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
    sequences = [prompt_ids + answer_ids[kind] for kind in KINDS]
    if len({len(sequence) for sequence in sequences}) != 1:
        raise AssertionError("Frozen equal-token candidates produced unequal sequences")
    input_ids = torch.tensor(sequences, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return answer_ids, count, input_ids, attention_mask


def intervention_position_mask(
    sequence_length: int,
    candidate_token_count: int,
    intervention_scope: str,
) -> tuple[bool, ...]:
    """Return the exact token-position mask for an intervention.

    Candidate likelihoods are read from the final query-token logit followed
    by continuation logits.  Discovery activations are measured at that final
    query token, so ``query_only`` is the primary estimand.  The other scopes
    are explicit controls/diagnostics rather than an implicit ``count + 1``
    suffix window.
    """
    if intervention_scope not in INTERVENTION_SCOPES:
        raise ValueError(
            f"Unknown intervention_scope={intervention_scope!r}; "
            f"expected one of {INTERVENTION_SCOPES}"
        )

    query_position = query_token_position(sequence_length, candidate_token_count)
    mask = [False] * sequence_length
    if intervention_scope in ("query_only", "query_plus_continuation"):
        mask[query_position] = True
    if intervention_scope in ("continuation_only", "query_plus_continuation"):
        for position in range(query_position + 1, sequence_length):
            mask[position] = True
    return tuple(mask)


@contextmanager
def ablate_neurons(
    model: Any,
    neurons_by_layer: Mapping[int, Sequence[int]],
    window_tokens: int | None = None,
    *,
    candidate_token_count: int | None = None,
    intervention_scope: str = "query_only",
) -> Iterator[None]:
    """Zero selected post-gating MLP units at an explicit token scope.

    ``window_tokens`` retains the legacy suffix-window API for external callers.
    New code must provide ``candidate_token_count`` and an explicit scope.
    """
    if candidate_token_count is None and window_tokens is None:
        raise ValueError("candidate_token_count or legacy window_tokens is required")
    if candidate_token_count is not None and window_tokens is not None:
        raise ValueError("Specify candidate_token_count or window_tokens, not both")
    if window_tokens is not None and window_tokens < 1:
        raise ValueError("window_tokens must be positive")
    handles = []
    try:
        for layer, neuron_ids in neurons_by_layer.items():
            ids = torch.tensor(sorted(set(neuron_ids)), dtype=torch.long)

            def hook(
                module: Any,
                inputs: tuple[torch.Tensor, ...],
                ids: torch.Tensor = ids,
            ) -> tuple[torch.Tensor, ...]:
                values = inputs[0]
                local_ids = ids.to(values.device)
                changed = values.clone()
                if candidate_token_count is None:
                    # Backward-compatible implementation of the old API.
                    changed[:, -int(window_tokens):, local_ids] = 0
                else:
                    position_mask = torch.tensor(
                        intervention_position_mask(
                            values.shape[1],
                            candidate_token_count,
                            intervention_scope,
                        ),
                        dtype=torch.bool,
                        device=values.device,
                    )
                    for position in torch.nonzero(
                        position_mask, as_tuple=False
                    ).flatten():
                        changed[:, position, local_ids] = 0
                return (changed, *inputs[1:])

            handles.append(
                mlp_neuron_module(model, layer).register_forward_pre_hook(hook)
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def score_candidates(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    row: Mapping[str, str],
    neurons_by_layer: Mapping[int, Sequence[int]] | None = None,
    intervention_scope: str = "query_only",
) -> dict[str, float]:
    answer_ids, count, input_ids, attention_mask = candidate_scoring_inputs(
        tokenizer, device, row
    )
    intervention_context = (
        ablate_neurons(
            model,
            neurons_by_layer,
            candidate_token_count=count,
            intervention_scope=intervention_scope,
        )
        if neurons_by_layer
        else nullcontext()
    )
    with intervention_context, torch.inference_mode():
        logits = _forward_last_logits(model, input_ids, attention_mask, count + 1)
        log_probs = torch.log_softmax(logits[:, :count, :].float(), dim=-1)
    scores: dict[str, float] = {}
    for index, kind in enumerate(KINDS):
        scores[kind] = float(
            sum(
                log_probs[index, position, token].item()
                for position, token in enumerate(answer_ids[kind])
            )
        )
    return scores


def capture_query_activations(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    rows: Sequence[Mapping[str, str]],
    layers: Sequence[int],
) -> dict[int, np.ndarray]:
    # Capture inside the exact scorer batch (prompt + each candidate), not a
    # shorter prompt-only pass.  With fused/low-precision attention kernels,
    # changing sequence length or batch topology can perturb an otherwise
    # causal prefix enough to invalidate a self-patch identity control.
    by_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    for row in rows:
        _, count, input_ids, attention_mask = candidate_scoring_inputs(
            tokenizer, device, row
        )
        position = query_token_position(input_ids.shape[1], count)
        captured: dict[int, torch.Tensor] = {}
        handles = []
        try:
            for layer in layers:

                def hook(
                    module: Any,
                    inputs: tuple[torch.Tensor, ...],
                    layer: int = layer,
                    position: int = position,
                ) -> None:
                    captured[layer] = (
                        inputs[0][:, position, :].detach().float().cpu()
                    )

                handles.append(
                    mlp_neuron_module(model, layer).register_forward_pre_hook(hook)
                )
            with torch.inference_mode():
                _forward_last_logits(
                    model,
                    input_ids,
                    attention_mask,
                    count + 1,
                )
        finally:
            for handle in handles:
                handle.remove()
        missing = set(layers) - set(captured)
        if missing:
            raise RuntimeError(f"Failed to capture layers: {sorted(missing)}")
        for layer in layers:
            candidate_states = captured[layer]
            reference = candidate_states[0]
            if not torch.equal(candidate_states, reference.expand_as(candidate_states)):
                max_difference = float(
                    (candidate_states - reference).abs().max().item()
                )
                raise RuntimeError(
                    "Candidate continuation leaked into the final-query state for "
                    f"{row['stimulus_id']} at layer {layer}; "
                    f"max_abs_difference={max_difference}"
                )
            by_layer[layer].append(reference.numpy().copy())
    return {layer: np.stack(by_layer[layer], axis=0) for layer in layers}


def standardized_difference(hidden: np.ndarray, correct: np.ndarray) -> np.ndarray:
    if hidden.ndim != 2 or correct.ndim != 2 or hidden.shape[1] != correct.shape[1]:
        raise ValueError("Activation matrices must be 2D with equal feature width")
    numerator = hidden.mean(axis=0) - correct.mean(axis=0)
    pooled = np.sqrt((hidden.var(axis=0, ddof=1) + correct.var(axis=0, ddof=1)) / 2)
    return numerator / np.maximum(pooled, 1e-6)


def select_neurons(
    activations: Mapping[int, np.ndarray],
    labels: Sequence[str],
    top_k: int,
) -> tuple[dict[int, list[int]], list[dict[str, Any]]]:
    hidden_mask = np.asarray([label == "hidden_failure" for label in labels])
    correct_mask = np.asarray([label == "correct" for label in labels])
    selected: dict[int, list[int]] = {}
    records: list[dict[str, Any]] = []
    for layer, values in activations.items():
        effect = standardized_difference(values[hidden_mask], values[correct_mask])
        indices = np.argsort(effect)[-top_k:][::-1]
        selected[layer] = [int(index) for index in indices]
        records.extend(
            {
                "layer": layer,
                "neuron": int(index),
                "standardized_hidden_minus_correct": float(effect[index]),
                "rank": rank,
            }
            for rank, index in enumerate(indices, start=1)
        )
    return selected, records


def random_neuron_sets(
    selected: Mapping[int, Sequence[int]],
    widths: Mapping[int, int],
    repetitions: int,
    seed: int,
) -> list[dict[int, list[int]]]:
    rng = np.random.default_rng(seed)
    controls: list[dict[int, list[int]]] = []
    for _ in range(repetitions):
        control: dict[int, list[int]] = {}
        for layer, chosen in selected.items():
            pool = np.setdiff1d(np.arange(widths[layer]), np.asarray(chosen))
            control[layer] = [int(value) for value in rng.choice(pool, len(chosen), replace=False)]
        controls.append(control)
    return controls


def winner(scores: Mapping[str, float]) -> str:
    return max(KINDS, key=lambda kind: scores[kind])


def focal_margin(scores: Mapping[str, float], competitor: str) -> float:
    return scores["queried_belief"] - scores[competitor]


def environment_record() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "cuda_available": cuda,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_total_bytes": (
            torch.cuda.get_device_properties(0).total_memory if cuda else None
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--scores", default=DEFAULT_SCORES)
    parser.add_argument("--layers", nargs="+", type=int, default=[8, 16, 24])
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--random-controls", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--baseline-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--intervention-scope",
        choices=INTERVENTION_SCOPES,
        default="query_only",
        help=(
            "Token positions ablated after selecting query-token activations; "
            "query_only is the primary estimand"
        ),
    )
    args = parser.parse_args()

    print(
        "This run tests whether a real native-neuron intervention pipeline can "
        "reproduce frozen candidate scores and causally perturb held-out exact winners.",
        flush=True,
    )
    started = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    scores_path = Path(args.scores)
    if not model_path.is_dir() or not scores_path.is_file():
        raise FileNotFoundError("Frozen model directory or score table is missing")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU or mock fallback is permitted")
    device = torch.device("cuda:0")

    all_rows = read_csv(scores_path)
    selected_rows = select_rows(all_rows, args.per_class, args.seed)
    write_csv(
        out_dir / "selected_rows.csv",
        [
            {
                "split": item.split,
                "outcome": item.outcome,
                "crossed_item_id": item.row["crossed_item_id"],
                "stimulus_id": item.row["stimulus_id"],
                "archived_winner": item.row["predicted_source_kind"],
                "archived_binding_margin": item.row["binding_margin"],
            }
            for item in selected_rows
        ],
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    n_layers = len(model_layers(model))
    if any(layer < 0 or layer >= n_layers for layer in args.layers):
        raise ValueError(f"Layer outside [0, {n_layers}): {args.layers}")

    # Gate 1: exact archived-score replay before any mechanistic analysis.
    baseline: dict[str, dict[str, float]] = {}
    baseline_records: list[dict[str, Any]] = []
    max_abs_difference = 0.0
    winner_matches = 0
    for index, item in enumerate(selected_rows, start=1):
        scores = score_candidates(model, tokenizer, device, item.row)
        archived = json.loads(item.row["candidate_sequence_logprobs_json"])
        differences = {kind: scores[kind] - float(archived[kind]) for kind in KINDS}
        max_abs_difference = max(
            max_abs_difference, max(abs(value) for value in differences.values())
        )
        observed_winner = winner(scores)
        winner_match = observed_winner == item.row["predicted_source_kind"]
        winner_matches += int(winner_match)
        baseline[item.row["stimulus_id"]] = scores
        baseline_records.append(
            {
                "split": item.split,
                "outcome": item.outcome,
                "stimulus_id": item.row["stimulus_id"],
                "archived_winner": item.row["predicted_source_kind"],
                "replayed_winner": observed_winner,
                "winner_match": int(winner_match),
                "max_candidate_abs_logprob_difference": max(
                    abs(value) for value in differences.values()
                ),
                **{f"replayed_{kind}": scores[kind] for kind in KINDS},
                **{f"archived_{kind}": float(archived[kind]) for kind in KINDS},
            }
        )
        print(f"Baseline replay {index}/{len(selected_rows)}", flush=True)
    write_csv(out_dir / "baseline_replay.csv", baseline_records)
    if winner_matches != len(selected_rows) or max_abs_difference > args.baseline_tolerance:
        raise RuntimeError(
            "Frozen score replay gate failed: "
            f"winner_matches={winner_matches}/{len(selected_rows)}, "
            f"max_abs_difference={max_abs_difference:.6f}"
        )

    discovery = [item for item in selected_rows if item.split == "discovery"]
    activations = capture_query_activations(
        model,
        tokenizer,
        device,
        [item.row for item in discovery],
        args.layers,
    )
    np.savez_compressed(
        out_dir / "discovery_query_activations.npz",
        **{f"layer_{layer}": values for layer, values in activations.items()},
    )
    selected_neurons, neuron_records = select_neurons(
        activations,
        [item.outcome for item in discovery],
        args.top_k,
    )
    write_csv(out_dir / "selected_neurons.csv", neuron_records)

    widths = {layer: activations[layer].shape[1] for layer in args.layers}
    controls = random_neuron_sets(
        selected_neurons,
        widths,
        args.random_controls,
        args.seed + 1,
    )

    test_rows = [item for item in selected_rows if item.split == "test"]
    intervention_records: list[dict[str, Any]] = []

    def evaluate_set(
        label: str,
        component_set: Mapping[int, Sequence[int]],
        control_index: int | None,
    ) -> None:
        for item in test_rows:
            base = baseline[item.row["stimulus_id"]]
            changed = score_candidates(
                model,
                tokenizer,
                device,
                item.row,
                component_set,
                intervention_scope=args.intervention_scope,
            )
            original = winner(base)
            changed_winner = winner(changed)
            competitor = original if original != "queried_belief" else max(
                (kind for kind in KINDS if kind != "queried_belief"),
                key=lambda kind: base[kind],
            )
            intervention_records.append(
                {
                    "component_set": label,
                    "intervention_scope": args.intervention_scope,
                    "control_index": "" if control_index is None else control_index,
                    "outcome": item.outcome,
                    "crossed_item_id": item.row["crossed_item_id"],
                    "stimulus_id": item.row["stimulus_id"],
                    "original_winner": original,
                    "intervention_winner": changed_winner,
                    "original_winner_preserved": int(changed_winner == original),
                    "belief_rescued": int(
                        item.outcome == "hidden_failure"
                        and changed_winner == "queried_belief"
                    ),
                    "competitor": competitor,
                    "baseline_belief_minus_competitor": focal_margin(base, competitor),
                    "intervention_belief_minus_competitor": focal_margin(
                        changed, competitor
                    ),
                    "margin_delta": focal_margin(changed, competitor)
                    - focal_margin(base, competitor),
                    **{f"baseline_{kind}": base[kind] for kind in KINDS},
                    **{f"intervention_{kind}": changed[kind] for kind in KINDS},
                }
            )

    evaluate_set("selected", selected_neurons, None)
    print("Selected-neuron intervention complete", flush=True)
    for index, control in enumerate(controls):
        evaluate_set("random_same_layer", control, index)
        print(
            f"Random control {index + 1}/{len(controls)} complete",
            flush=True,
        )
    write_csv(out_dir / "intervention_rows.csv", intervention_records)

    def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        hidden = [row for row in records if row["outcome"] == "hidden_failure"]
        correct = [row for row in records if row["outcome"] == "correct"]
        return {
            "n_rows": len(records),
            "hidden_margin_delta_mean": float(
                np.mean([float(row["margin_delta"]) for row in hidden])
            ),
            "correct_margin_delta_mean": float(
                np.mean([float(row["margin_delta"]) for row in correct])
            ),
            "hidden_rescue_rate": float(
                np.mean([int(row["belief_rescued"]) for row in hidden])
            ),
            "correct_winner_preservation": float(
                np.mean([int(row["original_winner_preserved"]) for row in correct])
            ),
            "hidden_original_error_preservation": float(
                np.mean([int(row["original_winner_preserved"]) for row in hidden])
            ),
        }

    selected_records = [
        row for row in intervention_records if row["component_set"] == "selected"
    ]
    control_summaries = []
    for index in range(len(controls)):
        records = [
            row
            for row in intervention_records
            if row["component_set"] == "random_same_layer"
            and int(row["control_index"]) == index
        ]
        control_summaries.append({"control_index": index, **summarize(records)})

    selected_summary = summarize(selected_records)
    random_hidden_effects = np.asarray(
        [row["hidden_margin_delta_mean"] for row in control_summaries]
    )
    selected_effect = selected_summary["hidden_margin_delta_mean"]
    empirical_p = float(
        (1 + np.sum(random_hidden_effects >= selected_effect))
        / (1 + len(random_hidden_effects))
    )
    result = {
        "evidence_class": "real_data_exploratory_smoke",
        "claim_eligible": False,
        "purpose": "validate score replay, real activation extraction, and causal intervention semantics",
        "model_path": str(model_path),
        "model_config_sha256": sha256(model_path / "config.json"),
        "model_index_sha256": sha256(model_path / "model.safetensors.index.json"),
        "tokenizer_sha256": sha256(model_path / "tokenizer.json"),
        "scores_path": str(scores_path),
        "scores_sha256": sha256(scores_path),
        "dtype": args.dtype,
        "layers": args.layers,
        "top_k_per_layer": args.top_k,
        "intervention_scope": args.intervention_scope,
        "intervention_scope_role": (
            "primary_query_state_estimand"
            if args.intervention_scope == "query_only"
            else (
                "negative_control"
                if args.intervention_scope == "continuation_only"
                else "diagnostic_combined_window"
            )
        ),
        "seed": args.seed,
        "selection_cell": {
            "pressure_type": "role_decoy",
            "context_target_tokens": 1024,
            "linguistic_axis": "description_order",
            "linguistic_arm": "role_first",
        },
        "split": {
            "discovery_worlds": sorted(
                item.row["crossed_item_id"] for item in discovery
            ),
            "test_worlds": sorted(item.row["crossed_item_id"] for item in test_rows),
            "world_disjoint": True,
        },
        "baseline_replay": {
            "rows": len(selected_rows),
            "winner_matches": winner_matches,
            "max_abs_logprob_difference": max_abs_difference,
            "tolerance": args.baseline_tolerance,
            "gate_pass": True,
        },
        "selected_neurons_by_layer": {
            str(layer): neurons for layer, neurons in selected_neurons.items()
        },
        "selected_intervention": selected_summary,
        "random_controls": control_summaries,
        "selected_hidden_effect_empirical_p_against_random": empirical_p,
        "interpretation_gate": (
            "selected_exceeds_all_random_smoke_controls"
            if selected_effect > random_hidden_effects.max()
            else "selected_does_not_exceed_all_random_smoke_controls"
        ),
        "environment": environment_record(),
        "elapsed_seconds": time.monotonic() - started,
    }
    (out_dir / "final_info.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "notes.txt").write_text(
        "This is a real-data exploratory smoke test, not confirmatory evidence.\n"
        "It uses discovery/test world separation but only three rows per outcome.\n"
        "The selected-neuron result must not be used in a paper claim until a fresh,\n"
        "powered, preregistered replication passes stability and exact-error gates.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
