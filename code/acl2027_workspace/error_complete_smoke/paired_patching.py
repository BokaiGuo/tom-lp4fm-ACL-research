#!/usr/bin/env python3
"""World-disjoint, bidirectional query-state interchange intervention.

This exploratory experiment finds matched rewrite pairs in which the same
world and candidate set produce a queried-belief winner in one realization
and a pairwise-correct other-agent winner in the other.  It selects a layer
only on discovery worlds, then tests whether swapping the native post-gating
MLP state at the final query token transfers both the correct decision and the
exact hidden wrong winner on held-out worlds.

The run is deliberately fail-closed and is not confirmatory evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiment import (
    DEFAULT_MODEL,
    DEFAULT_SCORES,
    KINDS,
    candidate_ids,
    capture_query_activations,
    environment_record,
    focal_margin,
    mlp_neuron_module,
    model_layers,
    query_token_position,
    read_csv,
    score_candidates,
    sha256,
    winner,
    write_csv,
)


DISCOVERY_PREFIXES = frozenset(f"stage58-crossed-{i:05d}" for i in range(20, 30))
TEST_PREFIXES = frozenset(f"stage58-crossed-{i:05d}" for i in range(30, 40))


@dataclass(frozen=True)
class RewritePair:
    split: str
    world: str
    hidden: dict[str, str]
    correct: dict[str, str]


def hidden_other_agent(row: Mapping[str, str]) -> bool:
    return (
        float(row["belief_logprob"]) > float(row["reality_logprob"])
        and row["predicted_source_kind"] == "other_agent"
    )


def pair_key(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    return (
        row["crossed_item_id"],
        row["pressure_type"],
        row["context_target_tokens"],
        row["linguistic_axis"],
    )


def build_rewrite_pairs(
    rows: Sequence[dict[str, str]], seed: int
) -> list[RewritePair]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[pair_key(row)].append(row)

    by_world: dict[str, list[tuple[dict[str, str], dict[str, str]]]] = defaultdict(list)
    for key, group in grouped.items():
        if len(group) != 2:
            continue
        hidden = [row for row in group if hidden_other_agent(row)]
        correct = [
            row for row in group if row["predicted_source_kind"] == "queried_belief"
        ]
        if len(hidden) != 1 or len(correct) != 1:
            continue
        if hidden[0]["candidate_answers_json"] != correct[0]["candidate_answers_json"]:
            raise ValueError(f"Candidate set changed inside rewrite pair: {key}")
        by_world[key[0]].append((hidden[0], correct[0]))

    rng = random.Random(seed)
    pairs: list[RewritePair] = []
    for split, allowed in (("discovery", DISCOVERY_PREFIXES), ("test", TEST_PREFIXES)):
        for world in sorted(allowed):
            candidates = list(by_world.get(world, []))
            if not candidates:
                continue
            # Random selection is seeded and occurs before any activation is inspected.
            hidden, correct = rng.choice(candidates)
            pairs.append(
                RewritePair(
                    split=split,
                    world=world,
                    hidden=hidden,
                    correct=correct,
                )
            )
    discovery = {pair.world for pair in pairs if pair.split == "discovery"}
    test = {pair.world for pair in pairs if pair.split == "test"}
    if discovery & test:
        raise AssertionError("Discovery/test world overlap")
    if len(discovery) < 6 or len(test) < 6:
        raise ValueError(
            f"Insufficient paired worlds: discovery={len(discovery)}, test={len(test)}"
        )
    return pairs


@contextmanager
def patch_query_post_gate(
    model: Any,
    layer: int,
    donor: torch.Tensor,
    candidate_token_count: int,
) -> Iterator[None]:
    """Replace the recipient's final-query post-gating MLP state."""
    if donor.ndim != 1:
        raise ValueError(f"Expected one donor vector, got shape {tuple(donor.shape)}")

    def hook(
        module: Any, inputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        values = inputs[0]
        if donor.numel() != values.shape[-1]:
            raise ValueError(
                f"Donor width {donor.numel()} != MLP width {values.shape[-1]}"
            )
        changed = values.clone()
        query_position = query_token_position(
            values.shape[1], candidate_token_count
        )
        changed[:, query_position, :] = donor.to(
            device=values.device, dtype=values.dtype
        )
        return (changed, *inputs[1:])

    handle = mlp_neuron_module(model, layer).register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def score_with_query_patch(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    recipient: Mapping[str, str],
    layer: int,
    donor: np.ndarray,
) -> dict[str, float]:
    token_count = len(next(iter(candidate_ids(tokenizer, recipient).values())))
    donor_tensor = torch.from_numpy(np.asarray(donor, dtype=np.float32))
    with patch_query_post_gate(model, layer, donor_tensor, token_count):
        return score_candidates(model, tokenizer, device, recipient)


def self_patch_identity_record(
    recipient: Mapping[str, str],
    layer: int,
    baseline: Mapping[str, float],
    self_patched: Mapping[str, float],
    tolerance: float,
) -> dict[str, Any]:
    """Record the no-op control obtained by patching a state into itself."""
    differences = {
        kind: float(self_patched[kind]) - float(baseline[kind]) for kind in KINDS
    }
    max_abs_difference = max(abs(value) for value in differences.values())
    baseline_winner = winner(baseline)
    patched_winner = winner(self_patched)
    return {
        "world": recipient["crossed_item_id"],
        "layer": layer,
        "recipient_stimulus_id": recipient["stimulus_id"],
        "baseline_winner": baseline_winner,
        "self_patched_winner": patched_winner,
        "winner_identity": int(patched_winner == baseline_winner),
        "max_candidate_abs_logprob_difference": max_abs_difference,
        "within_tolerance": int(max_abs_difference <= tolerance),
        **{f"difference_{kind}": value for kind, value in differences.items()},
    }


def prompt_sha256(row: Mapping[str, str]) -> str:
    return hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()


def capture_pair_states(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    pairs: Sequence[RewritePair],
    layers: Sequence[int],
) -> dict[str, dict[int, np.ndarray]]:
    states: dict[str, dict[int, np.ndarray]] = {}
    for index, pair in enumerate(pairs, start=1):
        rows = [pair.hidden, pair.correct]
        captured = capture_query_activations(model, tokenizer, device, rows, layers)
        for row_index, row in enumerate(rows):
            states[row["stimulus_id"]] = {
                layer: values[row_index].copy() for layer, values in captured.items()
            }
        print(f"Captured pair state {index}/{len(pairs)}", flush=True)
    return states


def direction_record(
    pair: RewritePair,
    layer: int,
    direction: str,
    baseline: Mapping[str, Mapping[str, float]],
    changed: Mapping[str, float],
    donor_stimulus_id: str,
    recipient: Mapping[str, str],
) -> dict[str, Any]:
    original_scores = baseline[recipient["stimulus_id"]]
    if direction == "correct_to_hidden":
        expected_winner = "queried_belief"
        comparison = "other_agent"
    elif direction == "hidden_to_correct":
        expected_winner = "other_agent"
        comparison = "other_agent"
    else:
        raise ValueError(direction)
    original_winner = winner(original_scores)
    patched_winner = winner(changed)
    before_margin = focal_margin(original_scores, comparison)
    after_margin = focal_margin(changed, comparison)
    # Positive oriented delta always means movement toward the donor decision.
    oriented_delta = (
        after_margin - before_margin
        if expected_winner == "queried_belief"
        else before_margin - after_margin
    )
    return {
        "split": pair.split,
        "world": pair.world,
        "layer": layer,
        "direction": direction,
        "linguistic_axis": pair.hidden["linguistic_axis"],
        "hidden_arm": pair.hidden["linguistic_arm"],
        "correct_arm": pair.correct["linguistic_arm"],
        "pressure_type": pair.hidden["pressure_type"],
        "context_target_tokens": pair.hidden["context_target_tokens"],
        "donor_stimulus_id": donor_stimulus_id,
        "recipient_stimulus_id": recipient["stimulus_id"],
        "original_winner": original_winner,
        "expected_donor_winner": expected_winner,
        "patched_winner": patched_winner,
        "exact_transfer": int(patched_winner == expected_winner),
        "baseline_belief_minus_other": before_margin,
        "patched_belief_minus_other": after_margin,
        "oriented_margin_delta": oriented_delta,
        **{f"patched_{kind}": changed[kind] for kind in KINDS},
    }


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    forward = [row for row in records if row["direction"] == "correct_to_hidden"]
    reverse = [row for row in records if row["direction"] == "hidden_to_correct"]
    forward_rate = float(np.mean([int(row["exact_transfer"]) for row in forward]))
    reverse_rate = float(np.mean([int(row["exact_transfer"]) for row in reverse]))
    return {
        "n_pairs": len(forward),
        "correct_to_hidden_exact_rate": forward_rate,
        "hidden_to_correct_exact_error_rate": reverse_rate,
        "error_complete_min_rate": min(forward_rate, reverse_rate),
        "bidirectional_mean_rate": (forward_rate + reverse_rate) / 2,
        "mean_oriented_margin_delta": float(
            np.mean([float(row["oriented_margin_delta"]) for row in records])
        ),
    }


def choose_layer(records: Sequence[Mapping[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    by_layer: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_layer[int(row["layer"])].append(row)
    summaries = [
        {"layer": layer, **summarize(layer_rows)}
        for layer, layer_rows in sorted(by_layer.items())
    ]
    selected = max(
        summaries,
        key=lambda row: (
            row["error_complete_min_rate"],
            row["bidirectional_mean_rate"],
            row["mean_oriented_margin_delta"],
            -row["layer"],
        ),
    )
    return int(selected["layer"]), summaries


def write_checksums(run_dir: Path, names: Sequence[str]) -> None:
    payload = {
        name: sha256(run_dir / name)
        for name in names
        if (run_dir / name).is_file()
    }
    (run_dir / "checksums.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--scores", default=DEFAULT_SCORES)
    parser.add_argument(
        "--layers", nargs="+", type=int, default=[4, 8, 12, 16, 20, 24, 27]
    )
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--baseline-tolerance", type=float, default=0.05)
    args = parser.parse_args()

    started = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; mock/CPU fallback is forbidden")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    scores_path = Path(args.scores)
    if not model_path.is_dir() or not scores_path.is_file():
        raise FileNotFoundError("Frozen model or score table missing")

    rows = read_csv(scores_path)
    pairs = build_rewrite_pairs(rows, args.seed)
    pair_rows: list[dict[str, Any]] = []
    for pair in pairs:
        pair_rows.append(
            {
                "split": pair.split,
                "world": pair.world,
                "pressure_type": pair.hidden["pressure_type"],
                "context_target_tokens": pair.hidden["context_target_tokens"],
                "linguistic_axis": pair.hidden["linguistic_axis"],
                "hidden_arm": pair.hidden["linguistic_arm"],
                "correct_arm": pair.correct["linguistic_arm"],
                "hidden_stimulus_id": pair.hidden["stimulus_id"],
                "correct_stimulus_id": pair.correct["stimulus_id"],
                "hidden_prompt_sha256": prompt_sha256(pair.hidden),
                "correct_prompt_sha256": prompt_sha256(pair.correct),
                "candidate_answers_json": pair.hidden["candidate_answers_json"],
            }
        )
    write_csv(out_dir / "rewrite_pairs.csv", pair_rows)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    if any(layer < 0 or layer >= len(model_layers(model)) for layer in args.layers):
        raise ValueError(f"Invalid layer list: {args.layers}")

    # Exact replay gate for every paired recipient/donor row.
    unique_rows: dict[str, dict[str, str]] = {}
    for pair in pairs:
        unique_rows[pair.hidden["stimulus_id"]] = pair.hidden
        unique_rows[pair.correct["stimulus_id"]] = pair.correct
    baseline: dict[str, dict[str, float]] = {}
    replay_records: list[dict[str, Any]] = []
    max_difference = 0.0
    for index, row in enumerate(unique_rows.values(), start=1):
        scores = score_candidates(model, tokenizer, device, row)
        archived = json.loads(row["candidate_sequence_logprobs_json"])
        row_difference = max(
            abs(scores[kind] - float(archived[kind])) for kind in KINDS
        )
        max_difference = max(max_difference, row_difference)
        observed = winner(scores)
        match = observed == row["predicted_source_kind"]
        replay_records.append(
            {
                "stimulus_id": row["stimulus_id"],
                "world": row["crossed_item_id"],
                "prompt_sha256": prompt_sha256(row),
                "archived_winner": row["predicted_source_kind"],
                "replayed_winner": observed,
                "winner_match": int(match),
                "max_abs_logprob_difference": row_difference,
            }
        )
        baseline[row["stimulus_id"]] = scores
        print(f"Baseline replay {index}/{len(unique_rows)}", flush=True)
    write_csv(out_dir / "baseline_replay.csv", replay_records)
    winner_matches = sum(int(row["winner_match"]) for row in replay_records)
    if winner_matches != len(replay_records) or max_difference > args.baseline_tolerance:
        raise RuntimeError(
            f"Replay gate failed: {winner_matches}/{len(replay_records)}, "
            f"max difference={max_difference}"
        )

    states = capture_pair_states(model, tokenizer, device, pairs, args.layers)
    np.savez_compressed(
        out_dir / "query_post_gate_states.npz",
        **{
            f"{stimulus_id}__layer_{layer}": values
            for stimulus_id, layers in states.items()
            for layer, values in layers.items()
        },
    )

    discovery_records: list[dict[str, Any]] = []
    discovery_pairs = [pair for pair in pairs if pair.split == "discovery"]
    for layer in args.layers:
        for pair in discovery_pairs:
            changed = score_with_query_patch(
                model,
                tokenizer,
                device,
                pair.hidden,
                layer,
                states[pair.correct["stimulus_id"]][layer],
            )
            discovery_records.append(
                direction_record(
                    pair,
                    layer,
                    "correct_to_hidden",
                    baseline,
                    changed,
                    pair.correct["stimulus_id"],
                    pair.hidden,
                )
            )
            changed = score_with_query_patch(
                model,
                tokenizer,
                device,
                pair.correct,
                layer,
                states[pair.hidden["stimulus_id"]][layer],
            )
            discovery_records.append(
                direction_record(
                    pair,
                    layer,
                    "hidden_to_correct",
                    baseline,
                    changed,
                    pair.hidden["stimulus_id"],
                    pair.correct,
                )
            )
        print(f"Discovery layer {layer} complete", flush=True)
    write_csv(out_dir / "discovery_layer_sweep.csv", discovery_records)
    selected_layer, layer_summaries = choose_layer(discovery_records)
    write_csv(out_dir / "discovery_layer_summary.csv", layer_summaries)
    print(f"Frozen selected layer: {selected_layer}", flush=True)

    test_records: list[dict[str, Any]] = []
    test_pairs = [pair for pair in pairs if pair.split == "test"]
    for pair in test_pairs:
        for direction, donor_row, recipient in (
            ("correct_to_hidden", pair.correct, pair.hidden),
            ("hidden_to_correct", pair.hidden, pair.correct),
        ):
            changed = score_with_query_patch(
                model,
                tokenizer,
                device,
                recipient,
                selected_layer,
                states[donor_row["stimulus_id"]][selected_layer],
            )
            test_records.append(
                direction_record(
                    pair,
                    selected_layer,
                    direction,
                    baseline,
                    changed,
                    donor_row["stimulus_id"],
                    recipient,
                )
            )
        print(f"Held-out pair {pair.world} complete", flush=True)
    write_csv(out_dir / "heldout_bidirectional_patch.csv", test_records)

    # Identity/no-op control: patch each held-out recipient with the state
    # captured from that exact same prompt at the selected layer.  This must
    # preserve both candidate scores (within replay tolerance) and the winner.
    self_patch_records: list[dict[str, Any]] = []
    for pair in test_pairs:
        for recipient in (pair.hidden, pair.correct):
            stimulus_id = recipient["stimulus_id"]
            changed = score_with_query_patch(
                model,
                tokenizer,
                device,
                recipient,
                selected_layer,
                states[stimulus_id][selected_layer],
            )
            self_patch_records.append(
                self_patch_identity_record(
                    recipient,
                    selected_layer,
                    baseline[stimulus_id],
                    changed,
                    args.baseline_tolerance,
                )
            )
    write_csv(out_dir / "heldout_self_patch_identity.csv", self_patch_records)
    self_patch_gate_pass = all(
        int(row["winner_identity"]) == 1 and int(row["within_tolerance"]) == 1
        for row in self_patch_records
    )
    if not self_patch_gate_pass:
        failures = sum(
            int(row["winner_identity"]) != 1 or int(row["within_tolerance"]) != 1
            for row in self_patch_records
        )
        raise RuntimeError(
            f"Self-patch identity gate failed for {failures}/{len(self_patch_records)} rows"
        )

    # Matched control: donor state from a different test world, same direction.
    control_records: list[dict[str, Any]] = []
    rotated = test_pairs[1:] + test_pairs[:1]
    for recipient_pair, donor_pair in zip(test_pairs, rotated):
        for direction, donor_row, recipient in (
            ("correct_to_hidden", donor_pair.correct, recipient_pair.hidden),
            ("hidden_to_correct", donor_pair.hidden, recipient_pair.correct),
        ):
            changed = score_with_query_patch(
                model,
                tokenizer,
                device,
                recipient,
                selected_layer,
                states[donor_row["stimulus_id"]][selected_layer],
            )
            record = direction_record(
                recipient_pair,
                selected_layer,
                direction,
                baseline,
                changed,
                donor_row["stimulus_id"],
                recipient,
            )
            record["donor_world"] = donor_pair.world
            control_records.append(record)
    write_csv(out_dir / "mismatched_world_control.csv", control_records)

    discovery_selected = [
        row for row in discovery_records if int(row["layer"]) == selected_layer
    ]
    result = {
        "evidence_class": "real_data_exploratory_paired_patching",
        "claim_eligible": False,
        "purpose": "test bidirectional exact-decision transfer with world-disjoint layer selection",
        "model_path": str(model_path),
        "model_config_sha256": sha256(model_path / "config.json"),
        "tokenizer_sha256": sha256(model_path / "tokenizer.json"),
        "scores_path": str(scores_path),
        "scores_sha256": sha256(scores_path),
        "seed": args.seed,
        "candidate_layers": args.layers,
        "selected_layer": selected_layer,
        "baseline_replay": {
            "rows": len(replay_records),
            "winner_matches": winner_matches,
            "max_abs_logprob_difference": max_difference,
            "gate_pass": True,
        },
        "discovery": summarize(discovery_selected),
        "heldout_matched_patch": summarize(test_records),
        "heldout_self_patch_identity": {
            "rows": len(self_patch_records),
            "winner_matches": sum(
                int(row["winner_identity"]) for row in self_patch_records
            ),
            "max_abs_logprob_difference": max(
                float(row["max_candidate_abs_logprob_difference"])
                for row in self_patch_records
            ),
            "tolerance": args.baseline_tolerance,
            "gate_pass": self_patch_gate_pass,
        },
        "heldout_mismatched_world_control": summarize(control_records),
        "environment": environment_record(),
        "elapsed_seconds": time.monotonic() - started,
    }
    (out_dir / "final_info.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "notes.txt").write_text(
        "Exploratory real-data interchange intervention. Layer selection used only\n"
        "discovery worlds; held-out test worlds were not used for selection. The\n"
        "20-world bridge remains too small for a confirmatory mechanism claim.\n",
        encoding="utf-8",
    )
    write_checksums(
        out_dir,
        [
            "rewrite_pairs.csv",
            "baseline_replay.csv",
            "query_post_gate_states.npz",
            "discovery_layer_sweep.csv",
            "discovery_layer_summary.csv",
            "heldout_bidirectional_patch.csv",
            "heldout_self_patch_identity.csv",
            "mismatched_world_control.csv",
            "final_info.json",
            "notes.txt",
        ],
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
