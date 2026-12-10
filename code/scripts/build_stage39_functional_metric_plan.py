#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the held-out downstream-functional metric audit plan."
    )
    parser.add_argument("--base-to-instruct-plan", required=True)
    parser.add_argument("--instruct-to-base-plan", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alpha", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_rows = _read_csv(args.base_to_instruct_plan) + _read_csv(
        args.instruct_to_base_plan
    )
    group_fields = (
        "stage34_transport_direction",
        "candidate_cell_id",
        "layer",
        "item_id",
    )
    grouped: dict[tuple[str, ...], dict[str, dict[str, str]]] = {}
    for row in source_rows:
        if float(row["stage36_alpha"]) != args.alpha:
            continue
        role = row["stage36_channel_role"]
        if role not in {"target", "wrong"}:
            continue
        key = tuple(row[field] for field in group_fields)
        grouped.setdefault(key, {})[role] = row

    plan_rows: list[dict[str, Any]] = []
    target_model = {
        "base_basis_to_instruct": "Qwen/Qwen2.5-7B-Instruct",
        "instruct_basis_to_base": "Qwen/Qwen2.5-7B",
    }
    for key, roles in sorted(grouped.items()):
        if set(roles) != {"target", "wrong"}:
            continue
        target = roles["target"]
        wrong = roles["wrong"]
        for covector_role, covector_channel in (
            ("target", target["target_channel"]),
            ("wrong", wrong["stage36_contrast_channel"]),
            ("random", "random_norm_matched"),
        ):
            plan_rows.append(
                {
                    "execution_id": "__".join(
                        [*key, f"functional_covector_{covector_role}"]
                    ),
                    "transport_direction": key[0],
                    "candidate_cell_id": key[1],
                    "layer": key[2],
                    "item_id": key[3],
                    "target_stimulus_id": target["target_stimulus_id"],
                    "target_channel": target["target_channel"],
                    "covector_role": covector_role,
                    "covector_channel": covector_channel,
                    "functional_scalar": "centered_one_vs_rest_logit",
                    "activation_site": "decoder_layer_final_token_output",
                    "target_model": target_model[key[0]],
                    "alpha": args.alpha,
                    "required_residuals": "raw,aligned,shuffled",
                    "evidence_tier": "planned_real_vjp_audit",
                }
            )

    _write_csv(output_dir / "stage39_functional_metric_plan.csv", plan_rows)
    n_named_groups = len(grouped)
    decision = {
        "decision": "stage39_functional_metric_protocol_ready",
        "n_plan_rows": len(plan_rows),
        "n_named_item_groups": n_named_groups,
        "n_covector_roles": 3,
        "alpha": args.alpha,
        "allowed_now": "Use this plan to extract target, wrong-channel, and norm-matched random downstream covectors on held-out items.",
        "forbidden_now": "Protocol readiness does not validate a downstream-functional metric or causal transport rescue.",
    }
    (output_dir / "stage39_functional_metric_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
