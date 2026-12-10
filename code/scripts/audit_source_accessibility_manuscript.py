#!/usr/bin/env python3
"""Check that the source-accessibility manuscript stays aligned with evidence."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "results/oral_readiness_pack_20260707"
MANUSCRIPT = ROOT / "docs/manuscript/source_accessibility_introduction_results.md"
OUTPUT = PACK / "source_accessibility_saturation_theory/manuscript_alignment_decision.json"


def main() -> None:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    decision = json.loads(
        (PACK / "stage52_independent_saturation_20260804/audit/stage52_independent_saturation_decision.json").read_text(encoding="utf-8")
    )
    matrix = list(csv.DictReader(
        (PACK / "stage52_independent_saturation_20260804/audit/stage52_independent_saturation_matrix.csv").open(encoding="utf-8")
    ))
    expected_strings = [
        f"{decision['pooled_saturation_residual']['mean']:.3f}",
        f"{decision['pooled_saturation_residual']['ci_low']:.3f}",
        f"{decision['pooled_saturation_residual']['ci_high']:.3f}",
    ]
    expected_strings.extend(f"{float(row['mean_saturation_residual']):.3f}" for row in matrix)
    checks = {
        "all_primary_numbers_present": all(value in text for value in expected_strings),
        "no_internal_stage_ids": re.search(r"\bStage[- ]?\d+\b", text, flags=re.IGNORECASE) is None,
        "no_runner_queue_smoke_language": re.search(r"\b(runner|queue|smoke)\b", text, flags=re.IGNORECASE) is None,
        "forbidden_unique_operator_blocked": "not a unique weakest-link" in text,
        "behavioral_scope_explicit": "The claim is deliberately behavioral" in text,
    }
    promoted = all(checks.values())
    result = {
        "decision": "source_accessibility_manuscript_aligned" if promoted else "source_accessibility_manuscript_alignment_failed",
        "checks": checks,
        "expected_primary_strings": expected_strings,
        "manuscript": str(MANUSCRIPT.relative_to(ROOT)),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not promoted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
