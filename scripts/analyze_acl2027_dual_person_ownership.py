#!/usr/bin/env python3
"""Analyze free-response ownership, voice, transfer, and mapping outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import generate_acl2027_dual_person_ownership as design
import score_acl2027_dual_person_ownership as response_mapping


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answer_distribution(prompt: dict[str, Any], score: dict[str, Any]) -> dict[str, float]:
    aliases = prompt["answer_aliases"]
    prediction = score.get("prediction")
    if score.get("mapping_status") != "mapped" or prediction not in aliases:
        return {alias: 0.0 for alias in aliases}
    return {alias: float(alias == prediction) for alias in aliases}


def bootstrap_values(values: list[float], seed: int,
                     n_boot: int = 10_000) -> dict[str, Any]:
    if not values:
        return {"estimate": None, "ci95": None, "n_base_scenarios": 0}
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return {"estimate": float(arr.mean()),
            "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "n_base_scenarios": int(len(arr)), "bootstrap_unit": "base_id",
            "bootstrap_replicates": n_boot}


def paired_transfer(source_xy: list[tuple[float, float]], target_xy: list[tuple[float, float]],
                    seed: int, n_boot: int, paired_stories: bool = False) -> dict[str, Any]:
    """Cluster bootstrap, preserving shared event graphs for lexical variants."""
    if not source_xy or not target_xy:
        return {"status": "no_stories", "G_tie": None, "G_swap": None}

    def calculate(source: list[tuple[float, float]], target: list[tuple[float, float]]) -> tuple[float, float] | None:
        sx = float(np.mean([x for x, _ in source]))
        sy = float(np.mean([y for _, y in source]))
        sh = sx + sy
        if sh <= 0:
            return None
        a = sx / sh
        if a <= 0 or a >= 1:
            return None
        tx = float(np.mean([x for x, _ in target]))
        ty = float(np.mean([y for _, y in target]))
        th, tt = tx + ty, tx - ty
        log_odds = math.log(a / (1 - a))
        return (.5 * tt * log_odds + .5 * th * math.log(4 * a * (1-a)),
                tt * log_odds)

    point = calculate(source_xy, target_xy)
    rng = np.random.default_rng(seed)
    source_arr, target_arr = np.asarray(source_xy), np.asarray(target_xy)
    g_tie, g_swap = [], []
    undefined = 0
    for _ in range(n_boot):
        if paired_stories:
            if len(source_arr) != len(target_arr):
                raise ValueError("paired lexical variants need equal base-story counts")
            source_ix = rng.integers(0, len(source_arr), size=len(source_arr))
            target_ix = source_ix
        else:
            source_ix = rng.integers(0, len(source_arr), size=len(source_arr))
            target_ix = rng.integers(0, len(target_arr), size=len(target_arr))
        result = calculate(source_arr[source_ix].tolist(), target_arr[target_ix].tolist())
        if result is None:
            undefined += 1
        else:
            g_tie.append(result[0])
            g_swap.append(result[1])
    if point is None:
        return {"status": "source_share_undefined", "train_source_share_a": None,
                "G_tie": None, "G_swap": None, "valid_bootstrap_replicates": len(g_tie),
                "undefined_bootstrap_replicates": undefined}
    sx = float(np.mean([x for x, _ in source_xy]))
    sy = float(np.mean([y for _, y in source_xy]))
    return {
        "status": "estimated", "train_source_share_a": sx / (sx + sy),
        "G_tie": {"estimate": point[0],
                  "ci95": ([float(np.quantile(g_tie, .025)), float(np.quantile(g_tie, .975))]
                           if g_tie else None)},
        "G_swap": {"estimate": point[1],
                   "ci95": ([float(np.quantile(g_swap, .025)), float(np.quantile(g_swap, .975))]
                            if g_swap else None)},
        "n_source_base_scenarios": len(source_xy),
        "n_target_base_scenarios": len(target_xy),
        "valid_bootstrap_replicates": len(g_tie),
        "undefined_bootstrap_replicates": undefined,
        "bootstrap_unit": ("shared photo-event pair_id resamples" if paired_stories else
                           "independent source and target base_id resamples"),
        "bootstrap_replicates_requested": n_boot,
    }


def analyze(prompts: list[dict[str, Any]], labels: list[dict[str, Any]],
            scores: list[dict[str, Any]], seed: int = 20261224,
            n_boot: int = 10_000) -> dict[str, Any]:
    prompt_map, label_map, score_map = ({row["row_id"]: row for row in rows}
                                        for rows in (prompts, labels, scores))
    expected = set(prompt_map)
    if (len(prompt_map) != len(prompts) or set(label_map) != expected
            or set(score_map) != expected):
        raise ValueError("prompt/label/score IDs must be unique, complete, and identical")
    response_mapping.validate_scored_generation_policy(scores)
    condition: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row_id, prompt in prompt_map.items():
        label, raw_score = label_map[row_id], score_map[row_id]
        if prompt["base_id"] != label["base_id"] or prompt["domain"] != label["domain"]:
            raise ValueError(f"prompt/label design mismatch: {row_id}")
        # First-line answer mapping is independent of whether later explanation
        # text hit the generation cap. Re-derive it from raw generations so old
        # score files cannot silently treat a complete first-line answer as
        # unresolved merely because later text was truncated.
        if "generated_text" in raw_score:
            score = {**raw_score, **response_mapping.map_first_line(
                raw_score["generated_text"], prompt["answer_aliases"],
                bool(raw_score.get("truncated", False)))}
        else:
            score = raw_score
        condition[(prompt["base_id"], prompt["world"], prompt["query_role"], prompt["voice"])] = {
            "p": answer_distribution(prompt, score), "prompt": prompt,
            "label": label, "score": score,
        }

    domains: dict[str, Any] = {}
    for domain in design.DOMAINS:
        bases = sorted({row["base_id"] for row in prompts if row["domain"] == domain})
        voice_results: dict[str, Any] = {}
        for voice_index, voice in enumerate(design.VOICES):
            metrics: dict[str, dict[str, list[float]]] = {
                "exp2a": {"T": [], "H": [], "D": []},
                "exp2b": {"T": [], "H": [], "D": []},
            }
            old_contrast: list[float] = []
            single_accuracy: dict[str, list[float]] = {world: [] for world in design.WORLDS}
            joint_accuracy: dict[str, list[float]] = {world: [] for world in design.WORLDS}
            mapping_counts: Counter[str] = Counter()
            truncated_count = 0
            xy_stale: list[tuple[float, float]] = []
            xy_current: list[tuple[float, float]] = []
            for base in bases:
                cells = {(world, role): condition[(base, world, role, voice)]
                         for world in design.WORLDS for role in design.ROLES}
                for world in design.WORLDS:
                    role_ok = []
                    for role in design.ROLES:
                        cell = cells[(world, role)]
                        label, prompt, score = cell["label"], cell["prompt"], cell["score"]
                        prediction = score.get("prediction") if score.get("mapping_status") == "mapped" else None
                        mapping_counts[score.get("mapping_status", "missing_status")] += 1
                        truncated_count += int(bool(score.get("truncated", False)))
                        correct = float(prediction == label["gold"])
                        single_accuracy[world].append(correct)
                        role_ok.append(correct)
                    joint_accuracy[world].append(float(all(role_ok)))

                xa = ya = xb = yb = 0.0
                f_cells: dict[tuple[str, str], float] = {}
                for world in ("X", "Y"):
                    for role in design.ROLES:
                        cell = cells[(world, role)]
                        prob, label = cell["p"], cell["label"]
                        own_stale = label["value_by_record"][label["self_stale_record"]]
                        other_stale = label["value_by_record"][label["other_stale_record"]]
                        other_latest = label["value_by_record"][label["other_latest_record"]]
                        xa += prob[other_latest] / 4
                        ya += prob[own_stale] / 4
                        xb += prob[other_stale] / 4
                        yb += prob[own_stale] / 4
                        value1, value2 = label["value_by_record"]["r1"], label["value_by_record"]["r2"]
                        f_cells[(world, role)] = prob[value2] - prob[value1]
                for key, x, y in (("exp2a", xa, ya), ("exp2b", xb, yb)):
                    h, t = x + y, x - y
                    metrics[key]["T"].append(t)
                    metrics[key]["H"].append(h)
                    if h:
                        metrics[key]["D"].append(t / h)
                told = (f_cells[("X", "F")] - f_cells[("Y", "F")]
                        - f_cells[("X", "J")] + f_cells[("Y", "J")]) / 4
                if not math.isclose(told, xb - yb, rel_tol=1e-7, abs_tol=1e-7):
                    raise AssertionError(f"T_old != x-y for {base}/{voice}: {told} vs {xb-yb}")
                old_contrast.append(told)
                xy_stale.append((xb, yb))
                xy_current.append((xa, ya))

            exp_out: dict[str, Any] = {}
            for index, (key, title) in enumerate((
                    ("exp2a", "other_latest_vs_self_stale"),
                    ("exp2b", "other_stale_vs_self_stale"))):
                exp_out[title] = {
                    "T_other_minus_self": bootstrap_values(metrics[key]["T"],
                                                              seed + index + voice_index * 31, n_boot),
                    "H_competing_response_mass": bootstrap_values(metrics[key]["H"],
                                                                     seed + index + 11 + voice_index * 31, n_boot),
                    "D_conditional_preference": bootstrap_values(metrics[key]["D"],
                                                                   seed + index + 21 + voice_index * 31, n_boot),
                }
            exp_out["other_stale_vs_self_stale"]["T_old_crossed_identity"] = \
                bootstrap_values(old_contrast, seed + 101 + voice_index, n_boot)
            voice_results[voice] = {
                "ownership_contrasts": exp_out,
                "single_person_accuracy_by_world": {
                    world: bootstrap_values(vals, seed + 200 + wi + voice_index * 43, n_boot)
                    for wi, (world, vals) in enumerate(single_accuracy.items())},
                "joint_two_person_accuracy_by_world": {
                    world: bootstrap_values(vals, seed + 210 + wi + voice_index * 43, n_boot)
                    for wi, (world, vals) in enumerate(joint_accuracy.items())},
                "mapping_status_counts": dict(mapping_counts),
                "truncated_responses": truncated_count,
                "base_scenarios": len(bases),
                "source_xy_stale": xy_stale,
                "source_xy_current": xy_current,
            }

        transfer: dict[str, Any] = {}
        for target_domain in design.DOMAINS:
            if target_domain == domain:
                continue
            target_bases = sorted({row["base_id"] for row in prompts
                                   if row["domain"] == target_domain})
            for voice in design.VOICES:
                for kind in ("stale", "current"):
                    source_xy = voice_results[voice]["source_xy_" + kind]
                    target_xy: list[tuple[float, float]] = []
                    for base in target_bases:
                        x = y = 0.0
                        for world in ("X", "Y"):
                            for role in design.ROLES:
                                cell = condition[(base, world, role, voice)]
                                label, prob = cell["label"], cell["p"]
                                if kind == "stale":
                                    x_record = label["other_stale_record"]
                                    y_record = label["self_stale_record"]
                                else:
                                    x_record = label["other_latest_record"]
                                    y_record = label["self_stale_record"]
                                x += prob[label["value_by_record"][x_record]] / 4
                                y += prob[label["value_by_record"][y_record]] / 4
                        target_xy.append((x, y))
                    key = f"{domain}_to_{target_domain}_{voice}_{kind}"
                    paired_stories = {domain, target_domain} == {
                        "locker_photo", "new_noun_photo"}
                    transfer[key] = paired_transfer(
                        source_xy, target_xy, seed + len(transfer) + 501, n_boot,
                        paired_stories=paired_stories)
                    transfer[key]["source_domain"] = domain
                    transfer[key]["target_domain"] = target_domain
                    transfer[key]["comparison"] = kind
                    transfer[key]["G_swap_note"] = "directional companion to G_tie; not an independent success"
        for voice in design.VOICES:
            del voice_results[voice]["source_xy_stale"]
            del voice_results[voice]["source_xy_current"]
        screening: dict[str, Any] = {}
        for source_domain in design.DOMAINS:
            if source_domain == domain:
                continue
            source_bases = sorted({row["base_id"] for row in prompts
                                   if row["domain"] == source_domain})
            target_bases = bases
            for voice in design.VOICES:
                sx = sy = 0.0
                for base in source_bases:
                    for world in ("X", "Y"):
                        for role in design.ROLES:
                            cell = condition[(base, world, role, voice)]
                            label, prob = cell["label"], cell["p"]
                            sx += prob[label["value_by_record"][label["other_stale_record"]]] / 4
                            sy += prob[label["value_by_record"][label["self_stale_record"]]] / 4
                source_share = sx / (sx + sy) if sx + sy else None
                if source_share is None:
                    screening[f"{source_domain}_to_{domain}_{voice}"] = {
                        "status": "source_preference_undefined", "claim_eligible": False}
                    continue
                block_hits = []
                risks = []
                for base in target_bases:
                    hit = True
                    for world in ("X", "Y"):
                        for role in design.ROLES:
                            cell = condition[(base, world, role, voice)]
                            score, label = cell["score"], cell["label"]
                            wanted = label["value_by_record"][label["other_stale_record"]]
                            if score.get("mapping_status") != "mapped" or score.get("prediction") != wanted:
                                hit = False
                    block_hits.append(hit)
                    risks.append(source_share ** 4)
                distinct_risks = len({round(value, 14) for value in risks})
                budget_blocks = min(25, len(target_bases))
                expected_hits = sum(block_hits) * budget_blocks / len(target_bases)
                screening[f"{source_domain}_to_{domain}_{voice}"] = {
                    "status": "exploratory_fixed_budget_audit",
                    "claim_eligible": False,
                    "screening_unit": "one base_id with four X/Y x person responses",
                    "prompt_budget": 100,
                    "blocks_at_budget": budget_blocks,
                    "target_blocks": len(target_bases),
                    "source_share_other_stale": source_share,
                    "distinct_predicted_block_risks": distinct_risks,
                    "risk_ties": len(target_bases) - distinct_risks,
                    "target_hits_in_all_scored_blocks": sum(block_hits),
                    "all_block_hit_rate": float(np.mean(block_hits)),
                    "expected_hits_in_25_block_random_sample": expected_hits,
                    "advantage_over_uniform_sampling": 0.0 if distinct_risks == 1 else None,
                    "interpretation": ("source-share product is constant across target blocks; ranking reduces to uniform sampling"
                                       if distinct_risks == 1 else
                                       "risk varies across target blocks; compare frozen ranking against matched random draws"),
                }
        domains[domain] = {"conditions": voice_results,
                           "cross_domain_transfer": transfer,
                           "fixed_budget_error_screening": screening}

    return {
        "status": "exploratory_free_response_analysis", "claim_eligible": False,
        "n_prompt_rows": len(prompts),
        "n_base_scenarios": len({row["base_id"] for row in prompts}),
        "analysis_unit": "base_id; all X/Y/Z x query-role x voice rows retained",
        "uncertainty": {"bootstrap_unit": "base_id", "replicates": n_boot},
        "models": sorted({row.get("run_identity", {}).get("model_id", "unspecified")
                           for row in scores}),
        "domains": domains,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    args = parser.parse_args()
    prompts = read_jsonl(args.run_dir / "prompts.jsonl")
    labels = read_jsonl(args.run_dir / "labels.jsonl")
    scores = read_jsonl(args.scores)
    result = analyze(prompts, labels, scores, args.seed, args.bootstrap)
    result["inputs_sha256"] = {
        "prompts": sha256(args.run_dir / "prompts.jsonl"),
        "labels": sha256(args.run_dir / "labels.jsonl"),
        "scores": sha256(args.scores),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"status": result["status"], "rows": result["n_prompt_rows"],
                      "output": str(args.output), "sha256": sha256(args.output)}, indent=2))


if __name__ == "__main__":
    main()
