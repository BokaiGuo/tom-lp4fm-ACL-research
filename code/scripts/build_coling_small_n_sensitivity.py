#!/usr/bin/env python3
"""World-level outlier and leave-one-world-out audit for Stage-58 prompts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


AXES = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
}
AXIS_LABELS = {
    "description_order": "Description order",
    "coreference_pronoun_ambiguity": "Reference form",
    "negation_evidential_wording": "Negation / evidence",
}
MODEL_ARGS = {
    "Qwen2.5-7B Instruct": "qwen25_7b",
    "Qwen2.5-3B Instruct": "qwen25_3b",
    "Qwen3-0.6B": "qwen3_06b",
    "Llama-3.2-3B Instruct": "llama32_3b",
}
FAMILIES = ("role_decoy", "object_decoy", "role_object_decoy")
LENGTHS = (1024, 2048)
COLORS = {
    "description_order": "#0072B2",
    "coreference_pronoun_ambiguity": "#CC79A7",
    "negation_evidential_wording": "#D55E00",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n: int) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def classify_interval(low: float, high: float) -> str:
    if low > 0:
        return "positive"
    if high < 0:
        return "negative"
    return "includes_zero"


def derive_world_effects(
    rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, float]], set[str], set[str]]:
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)

    deltas: dict[tuple[str, int, str, str], float] = {}
    prompt_keys: set[str] = set()
    stimulus_ids: set[str] = set()
    for parent_id, group in parents.items():
        base = group[0]
        crossed = base["crossed_item_id"]
        family = base["pressure_type"]
        length = int(base["context_target_tokens"])
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in group:
                if row["linguistic_axis"] == axis and row["linguistic_arm"] in {arm_a, arm_b}:
                    by_arm[row["linguistic_arm"]].append(row)
            counts = {arm: len(by_arm[arm]) for arm in (arm_a, arm_b)}
            if counts != {arm_a: 1, arm_b: 1}:
                raise ValueError(f"{parent_id}: {axis} arm counts {counts}")
            a, b = by_arm[arm_a][0], by_arm[arm_b][0]
            deltas[(crossed, length, family, axis)] = (
                float(b["binding_margin"]) - float(a["binding_margin"])
            )
            for row in (a, b):
                prompt_keys.add(row["stimulus_id"] + ":" + row["prompt_sha256"])
                stimulus_ids.add(row["stimulus_id"])

    worlds = sorted({key[0] for key in deltas})
    expected_keys = len(worlds) * len(LENGTHS) * len(FAMILIES) * len(AXES)
    if len(deltas) != expected_keys:
        raise ValueError(f"incomplete world grid: {len(deltas)} != {expected_keys}")

    effects: dict[str, dict[str, float]] = {axis: {} for axis in AXES}
    for axis in AXES:
        for world in worlds:
            length_effects = []
            for length in LENGTHS:
                role = deltas[(world, length, "role_decoy", axis)]
                obj = deltas[(world, length, "object_decoy", axis)]
                joint = deltas[(world, length, "role_object_decoy", axis)]
                length_effects.append(joint - 0.5 * (role + obj))
            effects[axis][world] = float(np.mean(length_effects))
    return effects, stimulus_ids, prompt_keys


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", metadata={"Software": "ToM COLING sensitivity audit"})


def plot_world_scatter(rows: list[dict[str, object]], output: Path) -> None:
    models = list(MODEL_ARGS)
    axes = list(AXES)
    fig, panels = plt.subplots(len(models), len(axes), figsize=(7.05, 6.2), sharex=True)
    for row_index, model in enumerate(models):
        for col_index, axis in enumerate(axes):
            ax = panels[row_index, col_index]
            subset = [row for row in rows if row["model"] == model and row["linguistic_axis"] == axis]
            subset.sort(key=lambda row: str(row["world_id"]))
            x = np.arange(1, len(subset) + 1)
            y = np.asarray([float(row["world_effect"]) for row in subset])
            mean = float(y.mean())
            ax.axhline(0, color="#777777", linewidth=0.65, linestyle="--", zorder=0)
            ax.axhline(mean, color=COLORS[axis], linewidth=1.15, zorder=1)
            ax.scatter(x, y, s=8, color=COLORS[axis], alpha=0.78, linewidths=0, zorder=2)
            if row_index == 0:
                ax.set_title(AXIS_LABELS[axis], fontsize=8.2, pad=4)
            if col_index == 0:
                ax.set_ylabel(model.replace(" Instruct", "\nInstruct"), fontsize=7.2)
            ax.tick_params(labelsize=6.2, length=2)
            ax.grid(axis="y", color="#E5E5E5", linewidth=0.45)
            ax.text(0.98, 0.92, f"mean {mean:+.2f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.1, color=COLORS[axis])
    for ax in panels[-1, :]:
        ax.set_xlabel("Frozen crossed-world index", fontsize=7)
        ax.set_xticks([1, 10, 20, 30, 40])
    fig.text(0.006, 0.5, "World-level joint-minus-average-single effect", rotation=90,
             va="center", fontsize=7.5)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.95, bottom=0.075, hspace=0.28, wspace=0.18)
    save_figure(fig, output / "world_effect_scatter")
    plt.close(fig)


def plot_loo(summary: list[dict[str, object]], output: Path) -> None:
    models = list(MODEL_ARGS)
    fig, panels = plt.subplots(1, 3, figsize=(7.05, 2.25), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, axis in zip(panels, AXES):
        subset = {str(row["model"]): row for row in summary if row["linguistic_axis"] == axis}
        for yi, model in zip(y, models):
            row = subset[model]
            low = float(row["loo_mean_min"])
            high = float(row["loo_mean_max"])
            mean = float(row["full_mean"])
            ax.plot([low, high], [yi, yi], color=COLORS[axis], linewidth=2.0, solid_capstyle="round")
            ax.scatter([mean], [yi], s=20, marker="D", facecolor="white",
                       edgecolor=COLORS[axis], linewidth=1.0, zorder=3)
        ax.axvline(0, color="#777777", linewidth=0.7, linestyle="--")
        ax.set_title(AXIS_LABELS[axis], fontsize=8.2, pad=4)
        ax.set_xlabel("Mean after dropping one world", fontsize=7)
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.45)
        ax.tick_params(labelsize=6.3, length=2)
    panels[0].set_yticks(y, [model.replace(" Instruct", "\nInstruct") for model in models], fontsize=6.7)
    fig.subplots_adjust(left=0.17, right=0.995, top=0.86, bottom=0.22, wspace=0.23)
    save_figure(fig, output / "leave_one_world_out_ranges")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    for argument in MODEL_ARGS.values():
        parser.add_argument("--" + argument.replace("_", "-"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        model: Path(getattr(args, argument))
        for model, argument in MODEL_ARGS.items()
    }

    all_effects: dict[str, dict[str, dict[str, float]]] = {}
    id_sets: dict[str, set[str]] = {}
    prompt_sets: dict[str, set[str]] = {}
    input_hashes: dict[str, str] = {}
    for model, path in paths.items():
        rows = read_csv(path)
        effects, ids, prompts = derive_world_effects(rows)
        all_effects[model] = effects
        id_sets[model] = ids
        prompt_sets[model] = prompts
        input_hashes[str(path)] = sha256(path)

    ids_align = len({frozenset(values) for values in id_sets.values()}) == 1
    prompts_align = len({frozenset(values) for values in prompt_sets.values()}) == 1
    rng = np.random.default_rng(6702)
    world_rows: list[dict[str, object]] = []
    loo_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for model in MODEL_ARGS:
        for axis in AXES:
            effect_map = all_effects[model][axis]
            worlds = sorted(effect_map)
            values = np.asarray([effect_map[world] for world in worlds])
            full_mean = float(values.mean())
            full_low, full_high = bootstrap_ci(values, rng, args.bootstrap_samples)
            full_class = classify_interval(full_low, full_high)
            order = np.argsort(np.abs(values))[::-1]
            ranks = np.empty(len(values), dtype=int)
            ranks[order] = np.arange(1, len(values) + 1)
            for world, value, rank in zip(worlds, values, ranks):
                world_rows.append({
                    "model": model,
                    "linguistic_axis": axis,
                    "world_id": world,
                    "world_effect": float(value),
                    "absolute_effect_rank": int(rank),
                    "full_mean": full_mean,
                })

            loo_means = []
            loo_classes = []
            for omitted_index, omitted_world in enumerate(worlds):
                kept = np.delete(values, omitted_index)
                loo_mean = float(kept.mean())
                loo_low, loo_high = bootstrap_ci(kept, rng, args.bootstrap_samples)
                loo_class = classify_interval(loo_low, loo_high)
                loo_means.append(loo_mean)
                loo_classes.append(loo_class)
                loo_rows.append({
                    "model": model,
                    "linguistic_axis": axis,
                    "omitted_world_id": omitted_world,
                    "omitted_world_effect": float(values[omitted_index]),
                    "loo_mean": loo_mean,
                    "loo_bootstrap_ci_low": loo_low,
                    "loo_bootstrap_ci_high": loo_high,
                    "loo_interval_class": loo_class,
                    "full_interval_class": full_class,
                    "full_class_preserved": int(loo_class == full_class),
                })
            loo_array = np.asarray(loo_means)
            most_influential = int(np.argmax(np.abs(loo_array - full_mean)))
            trim = max(1, int(0.1 * len(values)))
            trimmed = np.sort(values)[trim:-trim]
            absolute_total = float(np.abs(values).sum())
            summary_rows.append({
                "model": model,
                "linguistic_axis": axis,
                "n_worlds": len(values),
                "full_mean": full_mean,
                "full_bootstrap_ci_low": full_low,
                "full_bootstrap_ci_high": full_high,
                "full_interval_class": full_class,
                "world_median": float(np.median(values)),
                "world_min": float(values.min()),
                "world_max": float(values.max()),
                "ten_percent_trimmed_mean": float(trimmed.mean()),
                "same_sign_world_fraction": float(np.mean(np.sign(values) == np.sign(full_mean))),
                "largest_world_absolute_share": float(np.abs(values).max() / absolute_total) if absolute_total else 0.0,
                "top_four_world_absolute_share": float(np.sort(np.abs(values))[-4:].sum() / absolute_total) if absolute_total else 0.0,
                "loo_mean_min": float(loo_array.min()),
                "loo_mean_max": float(loo_array.max()),
                "loo_sign_preserved_all": int(np.all(np.sign(loo_array) == np.sign(full_mean))),
                "loo_full_class_preserved_fraction": float(np.mean(np.asarray(loo_classes) == full_class)),
                "maximum_absolute_loo_shift": float(np.max(np.abs(loo_array - full_mean))),
                "most_influential_omitted_world": worlds[most_influential],
                "most_influential_world_effect": float(values[most_influential]),
            })

    world_path = output / "world_effects.csv"
    loo_path = output / "leave_one_world_out.csv"
    summary_path = output / "small_n_sensitivity_summary.csv"
    write_csv(world_path, world_rows)
    write_csv(loo_path, loo_rows)
    write_csv(summary_path, summary_rows)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "coling-small-n-20260930",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    })
    plot_world_scatter(world_rows, output)
    plot_loo(summary_rows, output)

    non_null_rows = [row for row in summary_rows if row["full_interval_class"] != "includes_zero"]
    llama_description = next(
        row for row in summary_rows
        if row["model"] == "Llama-3.2-3B Instruct"
        and row["linguistic_axis"] == "description_order"
    )
    decision = {
        "decision": "small_n_world_sensitivity_audited",
        "complete": (
            ids_align
            and prompts_align
            and all(len(all_effects[model][axis]) == 40 for model in MODEL_ARGS for axis in AXES)
        ),
        "analysis_unit": "crossed world; each effect averages 1024 and 2048 token contexts",
        "n_models": len(MODEL_ARGS),
        "n_axes": len(AXES),
        "n_worlds_per_model_axis": 40,
        "score_ids_align": ids_align,
        "prompt_hashes_align": prompts_align,
        "bootstrap_samples": args.bootstrap_samples,
        "n_model_axis_cells": len(summary_rows),
        "n_non_null_full_interval_cells": len(non_null_rows),
        "all_12_signs_preserved_after_every_single_world_omission": all(
            bool(row["loo_sign_preserved_all"]) for row in summary_rows
        ),
        "all_non_null_interval_classes_preserved_after_every_omission": all(
            float(row["loo_full_class_preserved_fraction"]) == 1.0
            for row in non_null_rows
        ),
        "llama_description_null_class_preserved_fraction": llama_description[
            "loo_full_class_preserved_fraction"
        ],
        "largest_single_world_absolute_share_across_cells": max(
            float(row["largest_world_absolute_share"]) for row in summary_rows
        ),
        "input_sha256": input_hashes,
        "data_output_sha256": {
            world_path.name: sha256(world_path),
            loo_path.name: sha256(loo_path),
            summary_path.name: sha256(summary_path),
        },
        "allowed_now": "Report world-level dispersion, leave-one-world-out mean ranges, and whether the full bootstrap interval class survives each omission.",
        "forbidden_now": "Do not turn leave-one-world-out stability into model-family generality or a causal mechanism claim.",
    }
    decision_path = output / "small_n_sensitivity_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

