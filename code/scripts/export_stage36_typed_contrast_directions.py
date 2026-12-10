#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_same_length_patching import (  # noqa: E402
    CANDIDATE_KEYS,
    _answer_token_ids,
    _load_model,
    _module_weight,
    _refresh_row_token_positions,
)
from run_stage14_flip_budget_interventions import _read_csv, _read_stimuli  # noqa: E402


def _contrast_direction(model: Any, token_ids: dict[str, int], channel: str) -> Any:
    import torch

    weight = _module_weight(model.lm_head).float()
    target = weight[token_ids[channel]]
    others = torch.stack([weight[token_ids[key]] for key in CANDIDATE_KEYS if key != channel])
    direction = target - others.mean(dim=0)
    return (direction / direction.norm().clamp_min(1e-12)).to(dtype=torch.float16).cpu()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Stage-36 source-checkpoint typed contrasts.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--stimuli-jsonl", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default="auto", choices=["single", "auto", "cpu"])
    parser.add_argument("--dtype", default="float16", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--offload-folder", default="")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-direct-device-load", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    plan_rows = _read_csv(args.plan)
    stimuli = _read_stimuli(args.stimuli_jsonl)
    model_args = SimpleNamespace(
        model=args.model,
        device=args.device,
        device_map=args.device_map,
        dtype=args.dtype,
        max_memory=args.max_memory,
        offload_folder=args.offload_folder,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        no_direct_device_load=args.no_direct_device_load,
    )
    model, tokenizer, _device = _load_model(model_args)
    directions: dict[str, Any] = {}
    cache: dict[tuple[str, str], Any] = {}
    manifest: list[dict[str, Any]] = []
    eligible = [row for row in plan_rows if row["stage36_requires_external_contrast"] == "1"]
    for index, row in enumerate(eligible, start=1):
        target = _refresh_row_token_positions(dict(stimuli[row["target_stimulus_id"]]), tokenizer)
        channel = row["stage36_contrast_channel"]
        cache_key = (row["target_stimulus_id"], channel)
        direction = cache.get(cache_key)
        if direction is None:
            token_ids = _answer_token_ids(tokenizer, target)
            direction = _contrast_direction(model, token_ids, channel)
            cache[cache_key] = direction
        directions[row["execution_id"]] = direction
        manifest.append(
            {
                "execution_id": row["execution_id"],
                "candidate_cell_id": row["candidate_cell_id"],
                "item_id": row["item_id"],
                "layer": row["layer"],
                "channel_role": row["stage36_channel_role"],
                "contrast_channel": channel,
                "alpha": row["stage36_alpha"],
            }
        )
        if args.progress_every > 0 and (index == len(eligible) or index % args.progress_every == 0):
            print(f"stage36 contrasts exported {index}/{len(eligible)}", flush=True)
    artifact = {
        "format_version": 1,
        "source_model": args.model,
        "plan": args.plan,
        "directions": directions,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output)
    with output.with_suffix(".manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    decision = {
        "decision": "stage36_typed_contrast_directions_exported",
        "source_model": args.model,
        "n_direction_rows": len(directions),
        "n_unique_directions": len(cache),
        "artifact": str(output),
    }
    output.with_suffix(".json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
