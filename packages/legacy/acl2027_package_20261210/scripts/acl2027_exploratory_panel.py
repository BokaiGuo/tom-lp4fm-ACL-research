#!/usr/bin/env python3
"""Panel lookup for exploratory runs: frozen primary panel first, then an extension file.

The frozen primary panel (`results/coling2027/candidate_set_program_20261008/
frozen_model_panel.json`) is part of the freeze bundle and is never edited. Models added
after the freeze live in `runs/acl2027_extended_panel_20261209/panel_extended.json` and
carry the same fields the runner verifies: non-quantized bfloat16, runtime and revision
resolved, a `local_path`, and a `local_fingerprint` of per-file sha256 plus shard sizes.

An extended entry is *never* claim-eligible; it only makes the exploratory scorer able to
load a checkpoint that was not in the frozen panel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_acl2027_r5_olmo_panel_scoring import RefusedError  # noqa: E402

EXTENDED_PANEL = REPO / "runs/acl2027_extended_panel_20261209/panel_extended.json"


def _check(entry: dict[str, Any]) -> dict[str, Any]:
    if entry.get("precision") != "bfloat16" or entry.get("quantization_allowed") is not False:
        raise RefusedError(f"{entry.get('analysis_id')}: entry is not non-quantized bfloat16")
    if entry.get("runtime_ready") is not True or entry.get("revision_resolved") is not True:
        raise RefusedError(f"{entry.get('analysis_id')}: entry is not runtime/revision ready")
    return entry


def panel_entry(analysis_id: str) -> dict[str, Any]:
    from scripts.run_acl2027_behavioral_mainline_scoring import panel_entry as frozen_entry
    try:
        return frozen_entry(analysis_id)
    except RefusedError:
        pass
    if not EXTENDED_PANEL.is_file():
        raise RefusedError(f"{analysis_id!r} is not in the frozen panel and no extended panel exists")
    for m in json.loads(EXTENDED_PANEL.read_text())["models"]:
        if m["analysis_id"] == analysis_id:
            return _check(m)
    raise RefusedError(f"{analysis_id!r} is in neither the frozen nor the extended panel")
