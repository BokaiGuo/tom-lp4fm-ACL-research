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


DEFAULT_SURFACES = (
    "description_last",
    "queried_agent",
    "object_name",
    "source",
    "target",
    "initial_belief_binding",
    "move_reality_binding",
    "query_binding",
    "final_token",
    "random_token",
    "all_binding_markers",
)
CANDIDATE_KEYS = ("queried_belief", "reality", "other_agent", "object_distractor")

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


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _csv_int(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def _item_from_row(row: dict[str, Any]) -> Item:
    return Item(
        item_id=str(row["item_id"]),
        split=str(row.get("split", "test")),
        item_type=str(row["item_type"]),
        pressure_type=str(row["pressure_type"]),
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


def _refresh_row_token_positions(
    row: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    refreshed = dict(row)
    refreshed["token_positions_json"] = token_positions_for(
        prompt=str(row["prompt"]),
        item=_item_from_row(row),
        tokenizer=tokenizer,
    )
    return refreshed


def _read_score_index(path: str | Path | None) -> dict[str, dict[str, str]]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return {row["stimulus_id"]: row for row in csv.DictReader(handle)}


def _pair_key(row: dict[str, Any]) -> tuple[str, str, int, int, str]:
    return (
        str(row["item_id"]),
        str(row["pressure_type"]),
        int(row["context_target_tokens"]),
        int(row["shots"]),
        str(row["padding_type"]),
    )


def _make_pairs(
    rows: list[dict[str, Any]],
    clean_info: str,
    corrupt_info: str,
    pressure_types: set[str] | None,
    lengths: set[int] | None,
    max_pairs: int | None,
    score_index: dict[str, dict[str, str]] | None = None,
    require_corrupt_failure: bool = False,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    by_key: dict[tuple[str, str, int, int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        pressure = str(row["pressure_type"])
        length = int(row["context_target_tokens"])
        if pressure_types and pressure not in pressure_types:
            continue
        if lengths and length not in lengths:
            continue
        by_key[_pair_key(row)][str(row["info_level"])] = row
    pairs = []
    for key, infos in sorted(by_key.items()):
        if clean_info in infos and corrupt_info in infos:
            clean = infos[clean_info]
            corrupt = infos[corrupt_info]
            if int(clean["context_actual_tokens"]) != int(corrupt["context_actual_tokens"]):
                continue
            if require_corrupt_failure:
                if not score_index:
                    raise ValueError(
                        "--require-corrupt-failure requires --score-csv."
                    )
                corrupt_score = score_index.get(corrupt["stimulus_id"])
                if not corrupt_score:
                    continue
                typed_argmax = corrupt_score.get("typed_argmax", "")
                binding_margin = float(corrupt_score.get("binding_margin", "nan"))
                if typed_argmax == "queried_belief" and binding_margin >= 0:
                    continue
            pairs.append((clean, corrupt))
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    return pairs


def _candidate_answers(row: dict[str, Any]) -> dict[str, str]:
    raw = row.get("candidate_answers_json")
    if not raw:
        return {
            "queried_belief": row["belief_answer"],
            "reality": row["reality_answer"],
            "other_agent": row["other_agent_answer"],
            "object_distractor": row["distractor_answer"],
        }
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    return {str(key): str(value) for key, value in parsed.items()}


def _binding_metrics(logprobs: dict[str, float]) -> dict[str, Any]:
    competitor = max(
        (key for key in CANDIDATE_KEYS if key != "queried_belief"),
        key=lambda key: logprobs[key],
    )
    argmax = max(CANDIDATE_KEYS, key=lambda key: logprobs[key])
    return {
        "binding_margin": logprobs["queried_belief"] - logprobs[competitor],
        "typed_argmax": argmax,
        "typed_competitor": competitor,
    }


def _token_count_from_row(row: dict[str, Any], field: str, default: int) -> int:
    value = row.get(field)
    if value in ("", None):
        return default
    return int(value)


def _marker_positions(row: dict[str, Any], key: str) -> list[int]:
    positions = json.loads(row["token_positions_json"])
    if key not in positions:
        raise ValueError(f"{row['stimulus_id']} has no token position {key!r}.")
    marker = positions[key]
    if "token_prefix_lens" in marker:
        values = [int(value) for value in marker["token_prefix_lens"]]
    else:
        values = [int(marker["token_prefix_len"])]
    if not values or any(value < 0 for value in values):
        raise ValueError(f"{row['stimulus_id']} marker {key!r} was not found.")
    return values


def _marker_position(row: dict[str, Any], key: str) -> int:
    return _marker_positions(row, key)[0]


def _surface_positions(
    row: dict[str, Any],
    surface: str,
    sequence_length: int,
    seed: int,
) -> list[int]:
    if surface == "final_token":
        return [sequence_length - 1]
    if surface == "description_first":
        return [0]
    if surface == "description_last":
        description_tokens = _token_count_from_row(row, "description_token_count", 1)
        return [max(0, min(sequence_length - 1, description_tokens - 1))]
    if surface == "random_token":
        digest = hashlib.sha256(f"{seed}:{row['stimulus_id']}".encode("utf-8")).digest()
        value = int.from_bytes(digest[:4], "big")
        return [value % max(1, sequence_length - 1)]
    if surface == "all_binding_markers":
        keys = ("queried_agent", "object_name", "source", "target")
        return sorted({pos for key in keys for pos in _marker_positions(row, key)})
    if surface in SURFACE_GROUPS:
        return sorted(
            {
                pos
                for key in SURFACE_GROUPS[surface]
                for pos in _marker_positions(row, key)
            }
        )
    return _marker_positions(row, surface)


def _mock_logprobs(kind: str, pair_id: str, surface: str, seed: int) -> dict[str, float]:
    noise = random.Random(f"{seed}:{pair_id}:{kind}:{surface}")
    if kind == "clean":
        base = {
            "queried_belief": -0.55,
            "reality": -2.20,
            "other_agent": -2.35,
            "object_distractor": -2.40,
        }
    elif kind == "corrupt":
        base = {
            "queried_belief": -2.00,
            "reality": -0.85,
            "other_agent": -1.55,
            "object_distractor": -1.45,
        }
    else:
        gains = {
            "description_last": 0.20,
            "queried_agent": 0.55,
            "object_name": 0.55,
            "source": 0.75,
            "target": 0.45,
            "final_token": 0.25,
            "random_token": 0.05,
            "all_binding_markers": 0.90,
        }
        gain = gains.get(surface, 0.35)
        clean = _mock_logprobs("clean", pair_id, surface, seed)
        corrupt = _mock_logprobs("corrupt", pair_id, surface, seed)
        base = {
            key: corrupt[key] + gain * (clean[key] - corrupt[key])
            for key in CANDIDATE_KEYS
        }
    return {key: value + noise.uniform(-0.04, 0.04) for key, value in base.items()}


def _score_mock_pair(
    clean: dict[str, Any],
    corrupt: dict[str, Any],
    layer: int,
    surface: str,
    seed: int,
) -> dict[str, Any]:
    pair_id = f"{clean['item_id']}:{clean['context_target_tokens']}:{surface}:{layer}"
    clean_len = int(clean["context_actual_tokens"])
    corrupt_len = int(corrupt["context_actual_tokens"])
    clean_positions = _surface_positions(clean, surface, clean_len, seed)
    corrupt_positions = _surface_positions(corrupt, surface, corrupt_len, seed)
    clean_lp = _mock_logprobs("clean", pair_id, surface, seed)
    corrupt_lp = _mock_logprobs("corrupt", pair_id, surface, seed)
    patched_lp = _mock_logprobs("patched", pair_id, surface, seed)
    return _patch_row(
        clean,
        corrupt,
        layer,
        surface,
        clean_lp,
        corrupt_lp,
        patched_lp,
        clean_positions=clean_positions,
        corrupt_positions=corrupt_positions,
    )


def _answer_token_ids(tokenizer: Any, row: dict[str, Any]) -> dict[str, int]:
    out = {}
    for key, answer in _candidate_answers(row).items():
        ids = tokenizer.encode(" " + answer, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"{row['stimulus_id']} candidate {key}={answer!r} has {len(ids)} tokens."
            )
        out[key] = int(ids[0])
    return out


def _score_logits(logits: Any, token_ids: dict[str, int]) -> dict[str, float]:
    import torch

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return {key: float(log_probs[token_id].item()) for key, token_id in token_ids.items()}


def _score_final_hidden(model: Any, final_hidden: Any, token_ids: dict[str, int]) -> dict[str, float]:
    import torch

    with torch.inference_mode():
        lm_head = model.lm_head
        weight = _module_weight(lm_head)
        head_device = weight.device
        if str(head_device) == "cpu":
            hook = getattr(lm_head, "_hf_hook", None)
            execution_device = getattr(hook, "execution_device", None)
            if execution_device is not None:
                head_device = (
                    torch.device(f"cuda:{execution_device}")
                    if isinstance(execution_device, int)
                    else torch.device(execution_device)
                )
        head_input = final_hidden.to(device=head_device).unsqueeze(0)
        logits = lm_head(head_input)[0]
    return _score_logits(logits, token_ids)


def _module_weight(module: Any) -> Any:
    weight = getattr(module, "weight", None)
    if weight is None:
        raise ValueError(f"Module {type(module).__name__} has no weight tensor.")
    if str(weight.device) != "meta":
        return weight.detach()
    hook = getattr(module, "_hf_hook", None)
    weights_map = getattr(hook, "weights_map", None)
    if weights_map is None:
        raise RuntimeError(
            f"Module {type(module).__name__} has a meta weight without an Accelerate weights_map."
        )
    for key in ("weight", "lm_head.weight"):
        try:
            materialized = weights_map[key]
        except (KeyError, TypeError):
            continue
        if str(materialized.device) != "meta":
            return materialized.detach()
    raise RuntimeError(f"Could not materialize {type(module).__name__}.weight from Accelerate weights_map.")


def _decoder_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        return model.model.language_model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("Could not locate decoder layers on this model.")


def _backbone_model(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        return model.model.language_model
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer
    return model


def _layer_index(layer: int, n_layers: int) -> int:
    return layer if layer >= 0 else n_layers + layer


def _encode(tokenizer: Any, prompt: str, device: str) -> dict[str, Any]:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    return {key: value.to(device) for key, value in encoded.items()}


def _parse_max_memory(value: str | None) -> dict[Any, str] | None:
    if not value:
        return None
    out: dict[Any, str] = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                "--max-memory entries must use KEY=VALUE, for example 0=14GiB,cpu=48GiB."
            )
        key, memory = (piece.strip() for piece in part.split("=", 1))
        if key.startswith("cuda:"):
            key = key.split(":", 1)[1]
        out[int(key) if key.isdigit() else key] = memory
    return out or None


def _input_device_for_model(model: Any, fallback: str) -> str:
    try:
        embedding = model.get_input_embeddings()
        weight = getattr(embedding, "weight", None)
        if weight is not None and str(weight.device) != "meta":
            return str(weight.device)
    except Exception:
        pass
    for param in model.parameters():
        if str(param.device) != "meta":
            return str(param.device)
    return fallback


def _score_real_pair(
    clean: dict[str, Any],
    corrupt: dict[str, Any],
    layer: int,
    surface: str,
    seed: int,
    model: Any,
    tokenizer: Any,
    device: str,
) -> dict[str, Any]:
    import torch

    layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_idx = _layer_index(layer, len(layers))
    causal_path_note = _causal_path_note(layer, len(layers), surface)
    clean_encoded = _encode(tokenizer, clean["prompt"], device)
    corrupt_encoded = _encode(tokenizer, corrupt["prompt"], device)
    clean_len = int(clean_encoded["input_ids"].shape[1])
    corrupt_len = int(corrupt_encoded["input_ids"].shape[1])
    clean_positions = _surface_positions(clean, surface, clean_len, seed)
    corrupt_positions = _surface_positions(corrupt, surface, corrupt_len, seed)
    if len(clean_positions) != len(corrupt_positions):
        raise ValueError("Clean and corrupt patch position counts differ.")
    clean_token_ids = _answer_token_ids(tokenizer, clean)
    corrupt_token_ids = _answer_token_ids(tokenizer, corrupt)

    captured: dict[str, Any] = {}

    def capture_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["activation"] = hidden.detach()

    handle = layers[layer_idx].register_forward_hook(capture_hook)
    with torch.inference_mode():
        clean_outputs = backbone(
            **clean_encoded, output_hidden_states=False, use_cache=False
        )
    handle.remove()
    if "activation" not in captured:
        raise RuntimeError("Clean activation was not captured.")

    with torch.inference_mode():
        corrupt_outputs = backbone(
            **corrupt_encoded, output_hidden_states=False, use_cache=False
        )

    clean_activation = captured["activation"]

    def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        source = clean_activation.to(device=patched.device, dtype=patched.dtype)
        for clean_pos, corrupt_pos in zip(clean_positions, corrupt_positions):
            patched[:, corrupt_pos, :] = source[:, clean_pos, :]
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = layers[layer_idx].register_forward_hook(patch_hook)
    with torch.inference_mode():
        patched_outputs = backbone(
            **corrupt_encoded, output_hidden_states=False, use_cache=False
        )
    handle.remove()

    return _patch_row(
        clean=clean,
        corrupt=corrupt,
        layer=layer,
        surface=surface,
        clean_lp=_score_final_hidden(
            model, clean_outputs.last_hidden_state[0, -1, :], clean_token_ids
        ),
        corrupt_lp=_score_final_hidden(
            model, corrupt_outputs.last_hidden_state[0, -1, :], corrupt_token_ids
        ),
        patched_lp=_score_final_hidden(
            model, patched_outputs.last_hidden_state[0, -1, :], corrupt_token_ids
        ),
        clean_positions=clean_positions,
        corrupt_positions=corrupt_positions,
        causal_path_note=causal_path_note,
    )


def _score_real_pair_grid(
    clean: dict[str, Any],
    corrupt: dict[str, Any],
    layers_to_patch: tuple[int, ...],
    surfaces: tuple[str, ...],
    seed: int,
    model: Any,
    tokenizer: Any,
    device: str,
) -> list[dict[str, Any]]:
    import torch

    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_indices = {
        layer: _layer_index(layer, len(decoder_layers)) for layer in layers_to_patch
    }
    clean_encoded = _encode(tokenizer, clean["prompt"], device)
    corrupt_encoded = _encode(tokenizer, corrupt["prompt"], device)
    clean_len = int(clean_encoded["input_ids"].shape[1])
    corrupt_len = int(corrupt_encoded["input_ids"].shape[1])
    clean_positions_by_surface = {
        surface: _surface_positions(clean, surface, clean_len, seed)
        for surface in surfaces
    }
    corrupt_positions_by_surface = {
        surface: _surface_positions(corrupt, surface, corrupt_len, seed)
        for surface in surfaces
    }
    for surface in surfaces:
        if len(clean_positions_by_surface[surface]) != len(
            corrupt_positions_by_surface[surface]
        ):
            raise ValueError("Clean and corrupt patch position counts differ.")

    clean_position_union = sorted(
        {
            position
            for positions in clean_positions_by_surface.values()
            for position in positions
        }
    )
    clean_position_index = {
        position: offset for offset, position in enumerate(clean_position_union)
    }
    clean_token_ids = _answer_token_ids(tokenizer, clean)
    corrupt_token_ids = _answer_token_ids(tokenizer, corrupt)
    captured: dict[int, Any] = {}
    handles = []

    def make_capture(layer_idx: int) -> Any:
        def capture_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer_idx] = hidden[:, clean_position_union, :].detach()

        return capture_hook

    for layer_idx in sorted(set(layer_indices.values())):
        handles.append(
            decoder_layers[layer_idx].register_forward_hook(make_capture(layer_idx))
        )
    with torch.inference_mode():
        clean_outputs = backbone(
            **clean_encoded, output_hidden_states=False, use_cache=False
        )
    for handle in handles:
        handle.remove()
    missing = sorted(set(layer_indices.values()) - set(captured))
    if missing:
        raise RuntimeError(f"Clean activations were not captured for layers {missing}.")

    with torch.inference_mode():
        corrupt_outputs = backbone(
            **corrupt_encoded, output_hidden_states=False, use_cache=False
        )
    clean_lp = _score_final_hidden(
        model, clean_outputs.last_hidden_state[0, -1, :], clean_token_ids
    )
    corrupt_lp = _score_final_hidden(
        model, corrupt_outputs.last_hidden_state[0, -1, :], corrupt_token_ids
    )

    out = []
    for layer in layers_to_patch:
        layer_idx = layer_indices[layer]
        clean_activation = captured[layer_idx]
        for surface in surfaces:
            clean_positions = clean_positions_by_surface[surface]
            corrupt_positions = corrupt_positions_by_surface[surface]
            causal_path_note = _causal_path_note(layer, len(decoder_layers), surface)

            def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
                hidden = output[0] if isinstance(output, tuple) else output
                patched = hidden.clone()
                source = clean_activation.to(device=patched.device, dtype=patched.dtype)
                for clean_pos, corrupt_pos in zip(clean_positions, corrupt_positions):
                    source_offset = clean_position_index[clean_pos]
                    patched[:, corrupt_pos, :] = source[:, source_offset, :]
                if isinstance(output, tuple):
                    return (patched, *output[1:])
                return patched

            handle = decoder_layers[layer_idx].register_forward_hook(patch_hook)
            with torch.inference_mode():
                patched_outputs = backbone(
                    **corrupt_encoded, output_hidden_states=False, use_cache=False
                )
            handle.remove()
            patched_lp = _score_final_hidden(
                model, patched_outputs.last_hidden_state[0, -1, :], corrupt_token_ids
            )
            out.append(
                _patch_row(
                    clean=clean,
                    corrupt=corrupt,
                    layer=layer,
                    surface=surface,
                    clean_lp=clean_lp,
                    corrupt_lp=corrupt_lp,
                    patched_lp=patched_lp,
                    clean_positions=clean_positions,
                    corrupt_positions=corrupt_positions,
                    causal_path_note=causal_path_note,
                )
            )
            del patched_outputs
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    del clean_outputs, corrupt_outputs, captured
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def _patch_row(
    clean: dict[str, Any],
    corrupt: dict[str, Any],
    layer: int,
    surface: str,
    clean_lp: dict[str, float],
    corrupt_lp: dict[str, float],
    patched_lp: dict[str, float],
    clean_positions: list[int] | None = None,
    corrupt_positions: list[int] | None = None,
    causal_path_note: str = "",
) -> dict[str, Any]:
    clean_metrics = _binding_metrics(clean_lp)
    corrupt_metrics = _binding_metrics(corrupt_lp)
    patched_metrics = _binding_metrics(patched_lp)
    denom = clean_metrics["binding_margin"] - corrupt_metrics["binding_margin"]
    recovery = ""
    if abs(denom) > 1e-9:
        recovery = (
            patched_metrics["binding_margin"] - corrupt_metrics["binding_margin"]
        ) / denom
    row = {
        "item_id": clean["item_id"],
        "pressure_type": clean["pressure_type"],
        "context_target_tokens": clean["context_target_tokens"],
        "padding_type": clean["padding_type"],
        "shots": clean["shots"],
        "clean_info_level": clean["info_level"],
        "corrupt_info_level": corrupt["info_level"],
        "layer": layer,
        "surface": surface,
        "causal_path_note": causal_path_note,
        "clean_stimulus_id": clean["stimulus_id"],
        "corrupt_stimulus_id": corrupt["stimulus_id"],
        "clean_positions_json": json.dumps(clean_positions or [], sort_keys=True),
        "corrupt_positions_json": json.dumps(corrupt_positions or [], sort_keys=True),
        "clean_binding_margin": clean_metrics["binding_margin"],
        "corrupt_binding_margin": corrupt_metrics["binding_margin"],
        "patched_binding_margin": patched_metrics["binding_margin"],
        "patch_delta_vs_corrupt": (
            patched_metrics["binding_margin"] - corrupt_metrics["binding_margin"]
        ),
        "recovery_fraction": recovery,
        "clean_typed_argmax": clean_metrics["typed_argmax"],
        "corrupt_typed_argmax": corrupt_metrics["typed_argmax"],
        "patched_typed_argmax": patched_metrics["typed_argmax"],
    }
    for prefix, logprobs in [
        ("clean", clean_lp),
        ("corrupt", corrupt_lp),
        ("patched", patched_lp),
    ]:
        for key in CANDIDATE_KEYS:
            row[f"{prefix}_{key}_logprob"] = logprobs[key]
    return row


def _causal_path_note(layer: int, n_layers: int | None, surface: str) -> str:
    if n_layers is None:
        return ""
    layer_idx = _layer_index(layer, n_layers)
    if layer_idx == n_layers - 1 and surface != "final_token":
        return (
            "last_layer_non_final_surface_has_no_future_attention_path_to_next_token"
        )
    return ""


def _mean(values: list[float]) -> float | str:
    return sum(values) / len(values) if values else ""


def _se(values: list[float]) -> float | str:
    if len(values) <= 1:
        return ""
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(var) / math.sqrt(len(values))


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                str(row["pressure_type"]),
                str(row["surface"]),
                int(row["context_target_tokens"]),
                int(row["layer"]),
            )
        ].append(row)
    out = []
    for (pressure, surface, length, layer), group in sorted(groups.items()):
        deltas = [float(row["patch_delta_vs_corrupt"]) for row in group]
        recoveries = [
            float(row["recovery_fraction"])
            for row in group
            if row["recovery_fraction"] != ""
        ]
        out.append(
            {
                "pressure_type": pressure,
                "surface": surface,
                "context_target_tokens": length,
                "layer": layer,
                "n": len(group),
                "mean_patch_delta_vs_corrupt": _mean(deltas),
                "se_patch_delta_vs_corrupt": _se(deltas),
                "mean_recovery_fraction": _mean(recoveries),
                "se_recovery_fraction": _se(recoveries),
            }
        )
    return out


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


def _plot(summary: list[dict[str, Any]], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    surfaces = list(dict.fromkeys(row["surface"] for row in summary))
    values = []
    for surface in surfaces:
        surface_rows = [row for row in summary if row["surface"] == surface]
        vals = [float(row["mean_patch_delta_vs_corrupt"]) for row in surface_rows]
        values.append(sum(vals) / len(vals))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(surfaces, values, color="#4C78A8")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Mean patch delta vs corrupt")
    ax.set_title("Same-length L3 -> L1 patching smoke")
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_patch_delta_by_surface.png", dpi=180)
    plt.close(fig)

    rec_values = []
    for surface in surfaces:
        surface_rows = [
            row for row in summary if row["surface"] == surface and row["mean_recovery_fraction"] != ""
        ]
        vals = [float(row["mean_recovery_fraction"]) for row in surface_rows]
        rec_values.append(sum(vals) / len(vals) if vals else 0.0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(surfaces, rec_values, color="#54A24B")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.axhline(1, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Mean recovery fraction")
    ax.set_title("Recovery fraction by patch surface")
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_recovery_fraction_by_surface.png", dpi=180)
    plt.close(fig)


def _write_report(
    output_dir: Path,
    args: argparse.Namespace,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    rows: list[dict[str, Any]],
    summary: list[dict[str, Any]],
) -> None:
    top = sorted(
        summary,
        key=lambda row: float(row["mean_patch_delta_vs_corrupt"]),
        reverse=True,
    )[:8]
    causal_notes = sorted(
        {
            str(row["causal_path_note"])
            for row in rows
            if str(row.get("causal_path_note", ""))
        }
    )
    lines = [
        "# Same-Length Patching Report",
        "",
        f"- Mode: `{'mock' if args.mock else 'hidden-state'}`",
        f"- Model: `{args.model or 'mock'}`",
        f"- Pairs: `{len(pairs)}`",
        f"- Patch rows: `{len(rows)}`",
        f"- Layers: `{args.layers}`",
        f"- Surfaces: `{args.surfaces}`",
        f"- Require corrupt failure: `{args.require_corrupt_failure}`",
        f"- Score CSV: `{args.score_csv or ''}`",
        "",
        "## Top Mean Patch Deltas",
        "",
        "| pressure_type | surface | length | layer | n | mean_delta | mean_recovery |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in top:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["pressure_type"]),
                    str(row["surface"]),
                    str(row["context_target_tokens"]),
                    str(row["layer"]),
                    str(row["n"]),
                    f"{float(row['mean_patch_delta_vs_corrupt']):.3f}",
                    (
                        f"{float(row['mean_recovery_fraction']):.3f}"
                        if row["mean_recovery_fraction"] != ""
                        else ""
                    ),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Causal-Path Notes",
            "",
        ]
    )
    if causal_notes:
        lines.extend(f"- `{note}`" for note in causal_notes)
    else:
        lines.append("- No causal-path warnings for the selected layer/surfaces.")
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
        ]
    )
    if args.mock:
        lines.append(
            "This is a patching code-path smoke test only. It validates pairing, "
            "surface selection, metrics, summaries, and figures; it is not mechanism evidence."
        )
    else:
        lines.append(
            "This is activation-patching evidence only for the specified model, layer, "
            "surfaces, and promoted rows. A paper-level mechanism claim still requires "
            "selectivity over random/control surfaces and alignment with role-coded probe evidence."
        )
        if not args.require_corrupt_failure:
            lines.append(
                "This run did not require corrupt rows to be behaviorally failed; "
                "zero recovery may reflect no recoverable corruption rather than no causal path."
            )
    lines.append("")
    (output_dir / "same_length_patching_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run same-length L3 clean -> L1 corrupt activation patching."
    )
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--score-csv", default=None)
    parser.add_argument(
        "--require-corrupt-failure",
        action="store_true",
        help=(
            "Keep only pairs where the corrupt row is behaviorally corrupted "
            "according to --score-csv."
        ),
    )
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--clean-info", default="L3")
    parser.add_argument("--corrupt-info", default="L1")
    parser.add_argument("--pressure-types", default="object_decoy,role_object_decoy")
    parser.add_argument("--lengths", default="1024,2048")
    parser.add_argument("--layers", default="-1")
    parser.add_argument("--surfaces", default=",".join(DEFAULT_SURFACES))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--device-map",
        default="single",
        choices=["single", "auto", "cpu"],
        help=(
            "Model placement mode. 'single' preserves the historical single-device "
            "load, 'auto' uses Transformers/Accelerate layer dispatch and optional "
            "CPU offload, and 'cpu' forces CPU execution."
        ),
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument(
        "--max-memory",
        default="",
        help="Optional Accelerate memory map, e.g. 0=14GiB,cpu=48GiB.",
    )
    parser.add_argument(
        "--offload-folder",
        default="",
        help="Optional folder for Accelerate CPU/disk offload state.",
    )
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--no-direct-device-load",
        action="store_true",
        help=(
            "Disable direct single-device loading. By default CUDA loads use "
            "device_map={'': device} with low_cpu_mem_usage=True to avoid an "
            "extra model.to(cuda) memory spike."
        ),
    )
    parser.add_argument(
        "--refresh-token-positions",
        action="store_true",
        help=(
            "Recompute token_positions_json with the active tokenizer before "
            "patching. This is useful for old stimulus ledgers that predate "
            "story/query-local marker fields."
        ),
    )
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=101)
    return parser.parse_args()


def _load_qwen25_vl_text_decoder_only(
    model_name: str,
    config: Any,
    device: str,
    dtype: Any,
) -> Any:
    import json
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

    class VLTextDecoderForPatching(torch.nn.Module):
        def __init__(self, text_config: Any) -> None:
            super().__init__()
            self.config = text_config
            self.model = Qwen2_5_VLTextModel(text_config)
            self.lm_head = torch.nn.Linear(
                text_config.hidden_size,
                text_config.vocab_size,
                bias=False,
            )

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self.model(*args, **kwargs)

    text_config = config.text_config
    if dtype is None:
        dtype_value = getattr(text_config, "torch_dtype", None) or getattr(text_config, "dtype", None)
        dtype = getattr(torch, dtype_value, None) if isinstance(dtype_value, str) else dtype_value
    if dtype is None:
        dtype = torch.bfloat16

    snapshot = Path(
        snapshot_download(
            model_name,
            local_files_only=True,
            allow_patterns=["model.safetensors.index.json", "*.safetensors"],
        )
    )
    index_path = snapshot / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    wanted = {
        key: filename
        for key, filename in weight_map.items()
        if key.startswith("model.") or key == "lm_head.weight"
    }
    if not wanted:
        raise RuntimeError(f"No Qwen2.5-VL text-decoder weights found in {index_path}")

    previous_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = VLTextDecoderForPatching(text_config)
    finally:
        torch.set_default_dtype(previous_default_dtype)
    target_device = torch.device(device)
    model.to_empty(device=target_device)

    loaded: set[str] = set()
    for filename in sorted(set(wanted.values())):
        shard_keys = [key for key, shard in wanted.items() if shard == filename]
        partial_state = {}
        with safe_open(snapshot / filename, framework="pt", device="cpu") as handle:
            for key in shard_keys:
                partial_state[key] = handle.get_tensor(key).to(dtype=dtype)
                loaded.add(key)
        model.load_state_dict(partial_state, strict=False, assign=False)
        del partial_state
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    missing = sorted(set(wanted) - loaded)
    if missing:
        raise RuntimeError(f"Missing Qwen2.5-VL text-decoder weights: {missing[:8]}")
    meta_params = [name for name, param in model.named_parameters() if param.is_meta]
    if meta_params:
        raise RuntimeError(
            "Qwen2.5-VL text-decoder-only loader left parameters on meta device: "
            + ", ".join(meta_params[:8])
        )
    return model


def _load_model(args: argparse.Namespace) -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not args.model:
        raise SystemExit("--model is required unless --mock is set.")
    device_map_mode = getattr(args, "device_map", "single")
    if getattr(args, "load_in_8bit", False) and getattr(args, "load_in_4bit", False):
        raise SystemExit("Use at most one of --load-in-8bit and --load-in-4bit.")

    device = args.device
    if device_map_mode == "cpu":
        device = "cpu"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_map = {
        "auto": None,
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    kwargs: dict[str, Any] = {}
    torch_dtype = dtype_map[getattr(args, "dtype", "auto")]
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    direct_device_load = (
        device_map_mode == "single"
        and str(device).startswith("cuda")
        and not getattr(args, "no_direct_device_load", False)
    )
    accelerate_dispatch = device_map_mode == "auto"
    if direct_device_load:
        kwargs["device_map"] = {"": device}
        kwargs["low_cpu_mem_usage"] = True
    elif accelerate_dispatch:
        kwargs["device_map"] = "auto"
        kwargs["low_cpu_mem_usage"] = True
        max_memory = _parse_max_memory(getattr(args, "max_memory", ""))
        if max_memory:
            kwargs["max_memory"] = max_memory
        offload_folder = getattr(args, "offload_folder", "")
        if offload_folder:
            Path(offload_folder).mkdir(parents=True, exist_ok=True)
            kwargs["offload_folder"] = offload_folder

    if getattr(args, "load_in_8bit", False) or getattr(args, "load_in_4bit", False):
        from transformers import BitsAndBytesConfig

        if not accelerate_dispatch:
            kwargs["device_map"] = "auto"
            kwargs["low_cpu_mem_usage"] = True
            accelerate_dispatch = True
        if getattr(args, "load_in_8bit", False):
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_skip_modules=["lm_head"],
                llm_int8_enable_fp32_cpu_offload=True,
            )
        else:
            compute_dtype = torch_dtype or torch.float16
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=["lm_head"],
            )
    if accelerate_dispatch:
        max_memory = _parse_max_memory(getattr(args, "max_memory", ""))
        if max_memory:
            kwargs["max_memory"] = max_memory
        offload_folder = getattr(args, "offload_folder", "")
        if offload_folder:
            Path(offload_folder).mkdir(parents=True, exist_ok=True)
            kwargs["offload_folder"] = offload_folder
    config = AutoConfig.from_pretrained(args.model)
    if getattr(config, "model_type", "") == "qwen2_5_vl":
        if accelerate_dispatch or getattr(args, "load_in_8bit", False) or getattr(args, "load_in_4bit", False):
            raise SystemExit(
                "The custom Qwen2.5-VL text-decoder loader only supports single-device loading."
            )
        model = _load_qwen25_vl_text_decoder_only(
            args.model,
            config=config,
            device=device,
            dtype=torch_dtype,
        )
        direct_device_load = True
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if not direct_device_load and not accelerate_dispatch:
        model.to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    runtime_device = _input_device_for_model(model, device) if accelerate_dispatch else device
    return model, tokenizer, runtime_device


def main() -> None:
    args = parse_args()
    if args.mock and args.model:
        raise SystemExit("Use either --mock or --model, not both.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(args.input_jsonl)
    score_index = _read_score_index(args.score_csv)
    pairs = _make_pairs(
        rows,
        clean_info=args.clean_info,
        corrupt_info=args.corrupt_info,
        pressure_types=set(_csv(args.pressure_types)) if args.pressure_types else None,
        lengths=set(_csv_int(args.lengths)) if args.lengths else None,
        max_pairs=args.max_pairs,
        score_index=score_index,
        require_corrupt_failure=args.require_corrupt_failure,
    )
    if not pairs:
        raise SystemExit("No same-length clean/corrupt pairs found.")
    surfaces = _csv(args.surfaces)
    layers = _csv_int(args.layers)

    print(
        "Running same-length patching:",
        f"mode={'mock' if args.mock else 'hidden-state'}",
        f"pairs={len(pairs)}",
        f"layers={layers}",
        f"surfaces={surfaces}",
    )

    model = tokenizer = device = None
    if not args.mock:
        model, tokenizer, device = _load_model(args)
        if args.refresh_token_positions:
            pairs = [
                (
                    _refresh_row_token_positions(clean, tokenizer),
                    _refresh_row_token_positions(corrupt, tokenizer),
                )
                for clean, corrupt in pairs
            ]

    patch_rows: list[dict[str, Any]] = []
    for pair_index, (clean, corrupt) in enumerate(pairs, start=1):
        print(
            f"Patching pair {pair_index}/{len(pairs)}: "
            f"{clean['pressure_type']} length={clean['context_target_tokens']} "
            f"item={clean['item_id']}",
            flush=True,
        )
        if args.mock:
            for layer in layers:
                for surface in surfaces:
                    patch_rows.append(
                        _score_mock_pair(clean, corrupt, layer, surface, args.seed)
                    )
        else:
            patch_rows.extend(
                _score_real_pair_grid(
                    clean,
                    corrupt,
                    layers,
                    surfaces,
                    args.seed,
                    model,
                    tokenizer,
                    device,
                )
            )

    summary = _summary(patch_rows)
    _write_csv(output_dir / "patch_effects_by_surface.csv", patch_rows)
    _write_csv(output_dir / "patch_effect_summary.csv", summary)
    _plot(summary, output_dir)
    _write_report(output_dir, args, pairs, patch_rows, summary)
    print(f"wrote patch rows to {output_dir / 'patch_effects_by_surface.csv'}")
    print(f"wrote patch summary to {output_dir / 'patch_effect_summary.csv'}")
    print(f"wrote report to {output_dir / 'same_length_patching_report.md'}")


if __name__ == "__main__":
    main()
