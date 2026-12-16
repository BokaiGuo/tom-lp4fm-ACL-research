"""R1 wording variants for the behavioral-mainline renderers.

The active wording is one template per construction from
``acl2027_workspace/r1_wording_inventory_20261123.json``. By default every
construction uses variant 0, the production text, so banks render exactly as
before. ``set_world_wording`` switches to the variants assigned to one world;
the builders call it before rendering any row of that world, so that world's
cells, controls, and demonstrations all share one wording (protocol section 8).

Assignment rule: within a split, construction c gives world j (its
``split_index``) approved variant number ``(j + k_c) mod n_c``, where the
approved variants of c in that split are sorted and ``k_c`` is a seeded offset.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

INVENTORY_PATH = Path(__file__).resolve().parents[1] / "acl2027_workspace/r1_wording_inventory_20261123.json"
OFFSET_SEED = "20261123|r1_offset"

_INVENTORY: dict[str, Any] = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
PRODUCTION: dict[str, str] = {name: con["variants"][0] for name, con in _INVENTORY["constructions"].items()}
_ACTIVE: dict[str, str] = dict(PRODUCTION)
_ACTIVE_INDEX: dict[str, int] = {name: 0 for name in PRODUCTION}


def offset(construction: str) -> int:
    return int(hashlib.sha256(f"{OFFSET_SEED}|{construction}".encode()).hexdigest()[:8], 16)


def assignment_for(world: Mapping[str, Any], approved: Mapping[str, Mapping[str, list[int]]]) -> dict[str, int]:
    """Variant index per construction for one world under the approved variant lists."""
    out = {}
    for name in PRODUCTION:
        pool = sorted(approved.get(name, {}).get(world["split"], [])) or [0]
        out[name] = pool[(int(world["split_index"]) + offset(name)) % len(pool)]
    return out


def set_world_wording(world: Mapping[str, Any] | None, approved: Mapping[str, Mapping[str, list[int]]] | None) -> dict[str, int]:
    """Activate a world's wording; ``approved=None`` or ``world=None`` restores production text."""
    _ACTIVE.clear()
    _ACTIVE_INDEX.clear()
    if approved is None or world is None:
        _ACTIVE.update(PRODUCTION)
        _ACTIVE_INDEX.update({name: 0 for name in PRODUCTION})
    else:
        for name, idx in assignment_for(world, approved).items():
            _ACTIVE[name] = _INVENTORY["constructions"][name]["variants"][idx]
            _ACTIVE_INDEX[name] = idx
    return dict(_ACTIVE_INDEX)


def active_indices() -> dict[str, int]:
    return dict(_ACTIVE_INDEX)


def is_production() -> bool:
    return all(i == 0 for i in _ACTIVE_INDEX.values())


def T(construction: str, **values: str) -> str:
    """Render the active template of ``construction``; keyword names are placeholder names without braces."""
    text = _ACTIVE[construction]
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def load_approval(path: Path) -> dict[str, dict[str, list[int]]]:
    """Approved variants from ``build_acl2027_r1_annotation_packet.py score``; refuses incomplete scoring."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("complete") is not True:
        raise ValueError(f"{path}: R1 approval is not complete (adjudication missing)")
    return data["approved"]


_APPROVED: dict[str, dict[str, list[int]]] | None = None


def configure(approved: Mapping[str, Mapping[str, list[int]]] | None) -> None:
    """Set the approved variant lists for this build; ``None`` means production wording everywhere."""
    global _APPROVED
    _APPROVED = None if approved is None else {k: {s: list(v) for s, v in d.items()} for k, d in approved.items()}
    set_world_wording(None, None)


def configured() -> bool:
    return _APPROVED is not None


def use_world(world: Mapping[str, Any]) -> dict[str, int]:
    """Activate ``world``'s wording under the configured approval (production text if none)."""
    return set_world_wording(world, _APPROVED)
