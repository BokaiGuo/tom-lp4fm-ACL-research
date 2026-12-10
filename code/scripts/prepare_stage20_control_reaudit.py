#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed a Stage-20 re-audit from trusted effect rows.")
    parser.add_argument("--source-effects", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--drop-patch-types", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = Path(args.source_effects)
    with source_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    drop = {part.strip() for part in args.drop_patch_types.split(",") if part.strip()}
    kept = [row for row in rows if row.get("stage20_subspace_patch_type", "") not in drop]
    if not kept:
        raise SystemExit("No trusted rows remain after dropping selected patch types.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "stage20_readout_subspace_effects.partial.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    decision = {
        "decision": "stage20_control_reaudit_seed_ready",
        "source_effects": str(source_path),
        "drop_patch_types": sorted(drop),
        "n_source_rows": len(rows),
        "n_seed_rows": len(kept),
        "n_rows_to_recompute": len(rows) - len(kept),
        "output": str(output_path),
    }
    (output_dir / "stage20_control_reaudit_seed.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"seeded {len(kept)} trusted rows; {len(rows) - len(kept)} rows must be recomputed")


if __name__ == "__main__":
    main()
