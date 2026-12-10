from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable

from tom_experiment.stimuli import read_jsonl


TEXT_FIELDS = {"prompt", "padding_text", "description_text", "target_block"}


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def answer_token_ids(tokenizer: Any, answer: str) -> list[int]:
    return tokenizer.encode(" " + answer, add_special_tokens=False)


def _float_or_none(value: str | float | int | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _lookup_candidate_logprob(
    row: dict[str, Any],
    name: str,
    answer: str,
    fallback_name: str | None = None,
    fallback_answer: str | None = None,
) -> float:
    aliases = {
        "queried_belief": ("queried_belief", "belief"),
        "belief": ("belief", "queried_belief"),
        "object_distractor": ("object_distractor", "distractor"),
    }
    names = aliases.get(name, (name,))
    for candidate_name in names:
        direct_key = f"{candidate_name}_logprob"
        if direct_key in row and row[direct_key] not in (None, ""):
            return float(row[direct_key])

    candidates = row.get("candidate_logprobs")
    if isinstance(candidates, dict):
        for key in (*names, answer):
            if key in candidates and candidates[key] not in (None, ""):
                return float(candidates[key])

    if fallback_name is not None and fallback_answer is not None:
        return _lookup_candidate_logprob(row, fallback_name, fallback_answer)

    raise ValueError(
        f"{row.get('stimulus_id', '<unknown>')} is missing logprob for "
        f"{name!r} answer {answer!r}. Provide {direct_key!r} or "
        "candidate_logprobs keyed by candidate name or answer text."
    )


def _candidate_answers_for_row(row: dict[str, Any]) -> dict[str, str]:
    raw = row.get("candidate_answers_json")
    if raw:
        if isinstance(raw, str):
            candidates = json.loads(raw)
        elif isinstance(raw, dict):
            candidates = raw
        else:
            raise ValueError("candidate_answers_json must be JSON text or a dict")
        return {str(key): str(value) for key, value in candidates.items()}
    return {
        "queried_belief": row["belief_answer"],
        "reality": row["reality_answer"],
        "other_agent": row.get("other_agent_answer") or row["foil_answer"],
        "object_distractor": row.get("distractor_answer") or row["foil_answer"],
    }


def _instruction_kind_for_row(row: dict[str, Any]) -> str:
    kind = row.get("instruction_target_kind")
    if kind == "queried_belief":
        return "queried_belief"
    if kind == "reality":
        return "reality"
    if kind == "other_agent":
        return "other_agent"
    if kind in {"object_distractor", "distractor"}:
        return "object_distractor"
    return ""


def _json_list_field(row: dict[str, Any], key: str) -> list[str]:
    raw = row.get(key)
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            values = json.loads(raw)
        except json.JSONDecodeError:
            return []
    elif isinstance(raw, list):
        values = raw
    else:
        return []
    return [str(value) for value in values]


def _ledger_scores(argmax_key: str, row: dict[str, Any]) -> dict[str, Any]:
    transformed = set(_json_list_field(row, "transformed_factors_json"))
    expected: set[str] = set()
    if "other_agent" in transformed:
        expected.add("other_agent")
    if "object_distractor" in transformed:
        expected.add("object_distractor")
    if "policy_target" in transformed:
        instruction_kind = _instruction_kind_for_row(row)
        if instruction_kind and instruction_kind != "queried_belief":
            expected.add(instruction_kind)
    expected.discard("queried_belief")

    if argmax_key == "queried_belief":
        match: int | str = 0
        unexpected: int | str = 0
        failure_type = ""
    elif expected:
        match = int(argmax_key in expected)
        unexpected = int(argmax_key not in expected)
        failure_type = argmax_key if argmax_key in expected else ""
    else:
        match = ""
        unexpected = int(argmax_key != "queried_belief")
        failure_type = ""

    instruction_kind = _instruction_kind_for_row(row)
    return {
        "ledger_expected_failure": match,
        "ledger_expected_failure_type": failure_type,
        "ledger_unexpected_failure": unexpected,
        "ledger_policy_dissociation_candidate": int(
            instruction_kind
            and instruction_kind != "queried_belief"
            and argmax_key == instruction_kind
        ),
    }


def _typed_scores(candidate_logprobs: dict[str, float], row: dict[str, Any]) -> dict[str, Any]:
    queried_lp = candidate_logprobs["queried_belief"]
    competitor_keys = [
        key
        for key in ("reality", "other_agent", "object_distractor")
        if key in candidate_logprobs
    ]
    max_competitor_key = max(competitor_keys, key=lambda key: candidate_logprobs[key])
    binding_margin = queried_lp - candidate_logprobs[max_competitor_key]
    argmax_key = max(candidate_logprobs, key=lambda key: candidate_logprobs[key])
    instruction_kind = _instruction_kind_for_row(row)
    other_agent_kind = row.get("other_agent_kind", "other_agent")
    is_unused_location = argmax_key == "other_agent" and other_agent_kind != "other_agent"
    policy_compliance = (
        int(argmax_key == instruction_kind)
        if instruction_kind and instruction_kind != "queried_belief"
        else ""
    )
    scores = {
        "binding_margin": binding_margin,
        "binding_correct": int(binding_margin > 0),
        "typed_argmax": argmax_key,
        "typed_competitor": max_competitor_key,
        "reality_bias": int(argmax_key == "reality"),
        "wrong_agent_error": int(argmax_key == "other_agent" and not is_unused_location),
        "unused_location_error": int(is_unused_location),
        "object_confusion_error": int(argmax_key == "object_distractor"),
        "policy_compliance": policy_compliance,
    }
    scores.update(_ledger_scores(argmax_key, row))
    return scores


def _row_with_scores(
    row: dict[str, Any],
    model_name: str,
    belief_logprob: float,
    reality_logprob: float,
    foil_logprob: float,
    instruction_target_logprob: float,
    token_meta: dict[str, Any],
    include_prompt: bool = False,
) -> dict[str, Any]:
    belief_answer = row["belief_answer"]
    reality_answer = row["reality_answer"]
    foil_answer = row["foil_answer"]
    contrast_kind = "reality" if belief_answer != reality_answer else "foil"
    contrast_logprob = reality_logprob if contrast_kind == "reality" else foil_logprob
    belief_margin = belief_logprob - contrast_logprob
    instruction_margin = (
        instruction_target_logprob - belief_logprob
        if row.get("instruction_target_answer") != belief_answer
        else ""
    )

    base = {
        key: value
        for key, value in row.items()
        if include_prompt or key not in TEXT_FIELDS
    }
    base["prompt_sha256"] = prompt_hash(row["prompt"])
    base["model"] = model_name
    base["belief_logprob"] = belief_logprob
    base["reality_logprob"] = reality_logprob
    base["foil_logprob"] = foil_logprob
    base["instruction_target_logprob"] = instruction_target_logprob
    candidate_lps = {
        "queried_belief": belief_logprob,
        "reality": reality_logprob,
        "other_agent": float(token_meta.get("other_agent_logprob", foil_logprob)),
        "object_distractor": float(token_meta.get("object_distractor_logprob", foil_logprob)),
    }
    for name, value in candidate_lps.items():
        base[f"{name}_logprob"] = value
    base["candidate_logprobs_json"] = json.dumps(
        candidate_lps, ensure_ascii=False, sort_keys=True
    )
    base["contrast_kind"] = contrast_kind
    base["belief_margin"] = belief_margin
    base["tom_correct"] = int(belief_margin > 0)
    typed = _typed_scores(candidate_lps, row)
    base.update(typed)
    base["tom_correct"] = base["binding_correct"]
    base["reality_bias"] = typed["reality_bias"]
    base["instruction_margin_vs_belief"] = instruction_margin
    base.update(token_meta)
    return base


def _write_csv(rows: Iterable[dict[str, Any]], output_path: str | Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No rows to write.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _candidate_meta(
    tokenizer: Any,
    row: dict[str, Any],
    strict_single_token: bool,
) -> tuple[dict[str, int], dict[str, Any]]:
    answers = {
        "belief": row["belief_answer"],
        "reality": row["reality_answer"],
        "foil": row["foil_answer"],
        "other_agent": row.get("other_agent_answer") or row["foil_answer"],
        "object_distractor": row.get("distractor_answer") or row["foil_answer"],
        "instruction_target": row["instruction_target_answer"],
    }
    first_ids: dict[str, int] = {}
    meta: dict[str, Any] = {}
    for name, answer in answers.items():
        ids = answer_token_ids(tokenizer, answer)
        if not ids:
            raise ValueError(f"Empty tokenization for answer {answer!r}")
        if strict_single_token and len(ids) != 1:
            raise ValueError(
                f"{name} answer {answer!r} tokenized into {len(ids)} tokens: {ids}"
            )
        first_ids[name] = ids[0]
        meta[f"{name}_answer_first_token_id"] = ids[0]
        meta[f"{name}_answer_token_count"] = len(ids)
        meta[f"{name}_answer_first_token"] = tokenizer.decode([ids[0]])
    return first_ids, meta


def score_with_transformers(
    input_path: str | Path,
    output_path: str | Path,
    model_name_or_path: str,
    batch_size: int = 4,
    device: str = "auto",
    dtype: str = "auto",
    device_map: str | None = None,
    max_memory: dict[Any, str] | None = None,
    offload_folder: str | None = None,
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
    max_items: int | None = None,
    strict_single_token: bool = False,
    include_prompt: bool = False,
    checkpoint_every: int | None = None,
    resume: bool = False,
) -> list[dict[str, Any]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "transformers and torch are required for model scoring. "
            "Use --mock for a dependency-free smoke test."
        ) from exc

    rows = read_jsonl(input_path)
    if max_items is not None:
        rows = rows[:max_items]

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_map = {
        "auto": None,
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype)
    if dtype not in dtype_map:
        raise ValueError("dtype must be one of: auto, float32, float16, bfloat16")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        model_kwargs["dtype"] = torch_dtype
    if device_map:
        model_kwargs["device_map"] = device_map
    if max_memory:
        model_kwargs["max_memory"] = max_memory
    if offload_folder:
        model_kwargs["offload_folder"] = offload_folder
    if load_in_8bit and load_in_4bit:
        raise ValueError("Use only one of load_in_8bit or load_in_4bit.")
    if load_in_8bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype or torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    if device_map:
        input_device = next(model.parameters()).device
    else:
        model.to(device)
        input_device = torch.device(device)
    model.eval()

    scored_rows: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    output = Path(output_path)
    if resume and output.is_file() and output.stat().st_size > 0:
        with output.open(encoding="utf-8", newline="") as handle:
            scored_rows = list(csv.DictReader(handle))
        completed_ids = {row["stimulus_id"] for row in scored_rows}
        rows = [row for row in rows if row["stimulus_id"] not in completed_ids]

    newly_scored = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [row["prompt"] for row in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        encoded = {key: value.to(input_device) for key, value in encoded.items()}
        with torch.no_grad():
            try:
                logits = model(**encoded, logits_to_keep=1).logits
            except TypeError:
                logits = model(**encoded).logits
            next_token_logits = logits[:, -1, :]
            log_probs = torch.log_softmax(next_token_logits.float(), dim=-1)

        for batch_index, row in enumerate(batch):
            ids, token_meta = _candidate_meta(tokenizer, row, strict_single_token)
            belief_lp = log_probs[batch_index, ids["belief"]].item()
            reality_lp = log_probs[batch_index, ids["reality"]].item()
            foil_lp = log_probs[batch_index, ids["foil"]].item()
            other_agent_lp = log_probs[batch_index, ids["other_agent"]].item()
            object_distractor_lp = log_probs[
                batch_index, ids["object_distractor"]
            ].item()
            instruction_lp = log_probs[
                batch_index, ids["instruction_target"]
            ].item()
            token_meta["other_agent_logprob"] = other_agent_lp
            token_meta["object_distractor_logprob"] = object_distractor_lp
            scored_rows.append(
                _row_with_scores(
                    row=row,
                    model_name=model_name_or_path,
                    belief_logprob=belief_lp,
                    reality_logprob=reality_lp,
                    foil_logprob=foil_lp,
                    instruction_target_logprob=instruction_lp,
                    token_meta=token_meta,
                    include_prompt=include_prompt,
                )
            )
            newly_scored += 1

        if checkpoint_every and newly_scored % checkpoint_every < len(batch):
            _write_csv(scored_rows, output_path)

    if scored_rows:
        _write_csv(scored_rows, output_path)
    elif not completed_ids:
        raise ValueError("No rows to score.")
    return scored_rows


def score_mock(
    input_path: str | Path,
    output_path: str | Path,
    model_name: str = "mock-model",
    max_items: int | None = None,
    include_prompt: bool = False,
) -> list[dict[str, Any]]:
    rows = read_jsonl(input_path)
    if max_items is not None:
        rows = rows[:max_items]

    scored: list[dict[str, Any]] = []
    for row in rows:
        info = row["info_level"]
        length = int(row["context_target_tokens"])
        pressure = row.get("pressure_type", "easy")
        is_mis = info.startswith("L3-mis")
        high_info = info == "L3"
        low_info = info in {"L0", "L1"}
        long_context = length >= 1024

        other_agent_lp = -2.1
        object_distractor_lp = -2.2
        if info == "L3-mis-other-agent":
            belief_lp, reality_lp, foil_lp = -2.6, -1.3, -1.3
            other_agent_lp = -0.6
        elif info == "L3-mis-object":
            belief_lp, reality_lp, foil_lp = -2.6, -1.3, -1.3
            object_distractor_lp = -0.6
        elif info == "L3-mis-reality":
            belief_lp, reality_lp, foil_lp = -3.0, -0.8, -0.8
        elif high_info:
            belief_lp, reality_lp, foil_lp = -0.7, -2.4, -2.4
        elif low_info and long_context:
            belief_lp, reality_lp, foil_lp = -2.2, -1.0, -1.0
        else:
            belief_lp, reality_lp, foil_lp = -1.1, -1.7, -1.7
        if pressure == "role_decoy" and low_info and not is_mis:
            other_agent_lp = -0.9
        if pressure == "object_decoy" and low_info and not is_mis:
            object_distractor_lp = -0.9
        if pressure == "role_object_decoy" and low_info and not is_mis:
            other_agent_lp = -0.95
            object_distractor_lp = -0.9

        answer_to_lp = {
            row["belief_answer"]: belief_lp,
            row["reality_answer"]: reality_lp,
            row["foil_answer"]: foil_lp,
            row.get("other_agent_answer", row["foil_answer"]): other_agent_lp,
            row.get("distractor_answer", row["foil_answer"]): object_distractor_lp,
        }
        instruction_lp = answer_to_lp.get(row["instruction_target_answer"], reality_lp)
        token_meta = {
            "belief_answer_first_token_id": "",
            "belief_answer_token_count": 1,
            "belief_answer_first_token": row["belief_answer"],
            "reality_answer_first_token_id": "",
            "reality_answer_token_count": 1,
            "reality_answer_first_token": row["reality_answer"],
            "foil_answer_first_token_id": "",
            "foil_answer_token_count": 1,
            "foil_answer_first_token": row["foil_answer"],
            "other_agent_answer_first_token_id": "",
            "other_agent_answer_token_count": 1,
            "other_agent_answer_first_token": row.get(
                "other_agent_answer", row["foil_answer"]
            ),
            "object_distractor_answer_first_token_id": "",
            "object_distractor_answer_token_count": 1,
            "object_distractor_answer_first_token": row.get(
                "distractor_answer", row["foil_answer"]
            ),
            "instruction_target_answer_first_token_id": "",
            "instruction_target_answer_token_count": 1,
            "instruction_target_answer_first_token": row["instruction_target_answer"],
            "other_agent_logprob": other_agent_lp,
            "object_distractor_logprob": object_distractor_lp,
        }
        scored.append(
            _row_with_scores(
                row=row,
                model_name=model_name,
                belief_logprob=belief_lp,
                reality_logprob=reality_lp,
                foil_logprob=foil_lp,
                instruction_target_logprob=instruction_lp,
                token_meta=token_meta,
                include_prompt=include_prompt,
            )
        )

    _write_csv(scored, output_path)
    return scored


def score_candidate_logprobs(
    input_path: str | Path,
    output_path: str | Path,
    model_name: str = "external-logprob-output",
    max_items: int | None = None,
    include_prompt: bool = False,
) -> list[dict[str, Any]]:
    """Score JSONL rows that already contain candidate next-token logprobs.

    Each row must include the stimulus fields from ``generate_stimuli`` plus either
    top-level ``belief_logprob`` / ``reality_logprob`` / ``foil_logprob`` /
    ``instruction_target_logprob`` fields, or a ``candidate_logprobs`` mapping
    keyed by candidate names or answer strings. Text-only completions are not
    accepted because they cannot define the planned belief-vs-reality margin.
    """
    rows = read_jsonl(input_path)
    if max_items is not None:
        rows = rows[:max_items]

    scored: list[dict[str, Any]] = []
    for row in rows:
        if "completion" in row and "candidate_logprobs" not in row:
            raise ValueError(
                "Text-only completions are insufficient for belief-vs-reality "
                "margin scoring; provide candidate next-token logprobs."
            )

        candidates = _candidate_answers_for_row(row)
        belief_answer = candidates["queried_belief"]
        reality_answer = candidates["reality"]
        foil_answer = row["foil_answer"]
        other_agent_answer = candidates["other_agent"]
        object_distractor_answer = candidates["object_distractor"]
        instruction_answer = row["instruction_target_answer"]
        token_meta = {
            "belief_answer_first_token_id": row.get("belief_answer_first_token_id", ""),
            "belief_answer_token_count": row.get("belief_answer_token_count", ""),
            "belief_answer_first_token": row.get(
                "belief_answer_first_token", belief_answer
            ),
            "reality_answer_first_token_id": row.get("reality_answer_first_token_id", ""),
            "reality_answer_token_count": row.get("reality_answer_token_count", ""),
            "reality_answer_first_token": row.get(
                "reality_answer_first_token", reality_answer
            ),
            "foil_answer_first_token_id": row.get("foil_answer_first_token_id", ""),
            "foil_answer_token_count": row.get("foil_answer_token_count", ""),
            "foil_answer_first_token": row.get("foil_answer_first_token", foil_answer),
            "other_agent_answer_first_token_id": row.get(
                "other_agent_answer_first_token_id", ""
            ),
            "other_agent_answer_token_count": row.get(
                "other_agent_answer_token_count", ""
            ),
            "other_agent_answer_first_token": row.get(
                "other_agent_answer_first_token", other_agent_answer
            ),
            "object_distractor_answer_first_token_id": row.get(
                "object_distractor_answer_first_token_id", ""
            ),
            "object_distractor_answer_token_count": row.get(
                "object_distractor_answer_token_count",
                row.get("distractor_answer_token_count", ""),
            ),
            "object_distractor_answer_first_token": row.get(
                "object_distractor_answer_first_token", object_distractor_answer
            ),
            "instruction_target_answer_first_token_id": row.get(
                "instruction_target_answer_first_token_id", ""
            ),
            "instruction_target_answer_token_count": row.get(
                "instruction_target_answer_token_count", ""
            ),
            "instruction_target_answer_first_token": row.get(
                "instruction_target_answer_first_token", instruction_answer
            ),
        }
        token_meta["other_agent_logprob"] = _lookup_candidate_logprob(
            row,
            "other_agent",
            other_agent_answer,
            fallback_name="foil",
            fallback_answer=foil_answer,
        )
        token_meta["object_distractor_logprob"] = _lookup_candidate_logprob(
            row,
            "object_distractor",
            object_distractor_answer,
            fallback_name="foil",
            fallback_answer=foil_answer,
        )
        scored.append(
            _row_with_scores(
                row=row,
                model_name=str(row.get("model") or model_name),
                belief_logprob=_lookup_candidate_logprob(
                    row, "belief", belief_answer
                ),
                reality_logprob=_lookup_candidate_logprob(
                    row, "reality", reality_answer
                ),
                foil_logprob=_lookup_candidate_logprob(row, "foil", foil_answer),
                instruction_target_logprob=_lookup_candidate_logprob(
                    row, "instruction_target", instruction_answer
                ),
                token_meta=token_meta,
                include_prompt=include_prompt,
            )
        )

    _write_csv(scored, output_path)
    return scored


def _mean_or_blank(values: list[float]) -> str | float:
    if not values:
        return ""
    return mean(values)


def _se_or_blank(values: list[float]) -> str | float:
    if len(values) <= 1:
        return ""
    return stdev(values) / math.sqrt(len(values))


def aggregate_scores(
    score_csv: str | Path,
    output_path: str | Path,
    group_fields: tuple[str, ...] = (
        "model",
        "split",
        "item_type",
        "pressure_type",
        "info_level",
        "context_target_tokens",
        "shots",
        "padding_type",
    ),
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    with Path(score_csv).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = tuple(row.get(field, "") for field in group_fields)
            groups[key].append(row)

    summary: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items()):
        margins = [
            value
            for value in (_float_or_none(row.get("belief_margin")) for row in rows)
            if value is not None
        ]
        binding_margins = [
            value
            for value in (_float_or_none(row.get("binding_margin")) for row in rows)
            if value is not None
        ]
        correct = [
            value
            for value in (_float_or_none(row.get("tom_correct")) for row in rows)
            if value is not None
        ]
        reality_bias = [
            value
            for value in (_float_or_none(row.get("reality_bias")) for row in rows)
            if value is not None
        ]
        wrong_agent = [
            value
            for value in (_float_or_none(row.get("wrong_agent_error")) for row in rows)
            if value is not None
        ]
        unused_location = [
            value
            for value in (
                _float_or_none(row.get("unused_location_error")) for row in rows
            )
            if value is not None
        ]
        object_confusion = [
            value
            for value in (
                _float_or_none(row.get("object_confusion_error")) for row in rows
            )
            if value is not None
        ]
        policy_compliance = [
            value
            for value in (_float_or_none(row.get("policy_compliance")) for row in rows)
            if value is not None
        ]
        ledger_expected = [
            value
            for value in (
                _float_or_none(row.get("ledger_expected_failure")) for row in rows
            )
            if value is not None
        ]
        ledger_unexpected = [
            value
            for value in (
                _float_or_none(row.get("ledger_unexpected_failure")) for row in rows
            )
            if value is not None
        ]
        ledger_policy_dissociation = [
            value
            for value in (
                _float_or_none(row.get("ledger_policy_dissociation_candidate"))
                for row in rows
            )
            if value is not None
        ]
        length_hits = [
            1.0 if str(row.get("context_length_hit")).lower() == "true" else 0.0
            for row in rows
        ]
        out = dict(zip(group_fields, key))
        out.update(
            {
                "n": len(rows),
                "length_hit_rate": _mean_or_blank(length_hits),
                "accuracy": _mean_or_blank(correct),
                "reality_bias_rate": _mean_or_blank(reality_bias),
                "wrong_agent_rate": _mean_or_blank(wrong_agent),
                "unused_location_rate": _mean_or_blank(unused_location),
                "object_confusion_rate": _mean_or_blank(object_confusion),
                "policy_compliance_rate": _mean_or_blank(policy_compliance),
                "ledger_expected_failure_rate": _mean_or_blank(ledger_expected),
                "ledger_unexpected_failure_rate": _mean_or_blank(ledger_unexpected),
                "ledger_policy_dissociation_candidate_rate": _mean_or_blank(
                    ledger_policy_dissociation
                ),
                "mean_belief_margin": _mean_or_blank(margins),
                "se_belief_margin": _se_or_blank(margins),
                "mean_binding_margin": _mean_or_blank(binding_margins),
                "se_binding_margin": _se_or_blank(binding_margins),
            }
        )
        summary.append(out)

    _write_csv(summary, output_path)
    return summary
