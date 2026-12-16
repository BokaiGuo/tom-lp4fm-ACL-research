#!/usr/bin/env python3
"""Directional mask probe: does the instruction supply a mask, or only a bias?

The first mask probe confounded two readings. Qwen rose from 0.150 to 0.542 under a
licensing instruction, but a model that simply prefers the queried-belief candidate
whenever it is told to "be careful" would rise too, and Llama *fell* to 0.525 while its
winners shifted toward `reality` — consistent with the instruction being bound to the
wrong referent rather than with a mask at all.

This probe makes the instruction two-sided. The same record is scored under an
instruction that licenses the *belief* answer and under one that licenses the *reality*
answer, with matched wording and length:

  mask_belief   "She did not observe the move, so only her own placement counts."
  mask_reality  "She did observe the move, so the later location is what she knows."

If the model follows instructions, the two conditions must diverge in opposite
directions. If it answers `queried_belief` under both, the first probe measured a fixed
candidate bias, not a mask. If it answers `reality` under both, likewise.

Cells: PM (placement + move) and FULL. 120 discovery worlds, 8 prompts per world.
Condition std x PM must reproduce the lattice P+M cell byte for byte.

Pre-registration: docs/research/acl2027_mask_direction_prereg_20261209.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.acl2027_mask_probe as MP  # noqa: E402

STD = MP.STD_TASK
MP.TASK_LINES = {
    "std": STD,
    "mask_belief": STD + " She did not observe the move, so only her own placement counts.",
    "mask_reality": STD + " She did observe the move, so the later location is what she knows.",
    "mask_len": STD + " Keep the reply short and copy the wording of the record: no "
                      "explanation, no extra punctuation, and no further detail of any kind.",
}
MP.OUT = REPO / "runs/acl2027_mask_direction_probe_20261209"
MP.RESULTS = REPO / "results/acl2027/mask_direction_probe_20261209"
MP.PREREG = "docs/research/acl2027_mask_direction_prereg_20261209.md"


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        print(json.dumps(MP.build(), indent=2))
    elif cmd == "score":
        print(json.dumps(MP.score(sys.argv[2]), indent=2))
    elif cmd == "analyze":
        print(json.dumps(MP.analyze(sys.argv[2:]), indent=2))
    else:
        raise SystemExit("usage: build | score MODEL | analyze MODEL...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
