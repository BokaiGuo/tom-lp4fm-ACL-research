#!/usr/bin/env python3
"""Rebuild the Experiment A/B banks with an extra tokenizer from the exploratory panel.

The frozen panel is fixed at four models and `load_panel_tokenizers` enforces that, so a
panel with a fifth entry is refused. This wrapper loads the four frozen tokenizers, adds
one from the exploratory panel, and calls the ordinary builders with the merged tokenizer
map. Prompts are unaffected by which tokenizers are present; the caller is expected to
verify that every `prompt_sha256` matches the frozen bank before scoring anything new.

Usage:
  python3 scripts/build_acl2027_mainline_banks_five_tokenizers.py A
  python3 scripts/build_acl2027_mainline_banks_five_tokenizers.py B
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from transformers import AutoTokenizer  # noqa: E402

import scripts.build_acl2027_behavioral_mainline_banks as A  # noqa: E402
import scripts.build_acl2027_behavioral_mainline_experiment_b as B  # noqa: E402
from scripts.build_acl2027_fresh_controlled_corpus import load_panel_tokenizers  # noqa: E402

FROZEN = REPO / "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"
EXTENDED = REPO / "runs/acl2027_extended_panel_20261209/panel_extended.json"
CORPUS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120"
OUT_A = REPO / "runs/acl2027_mainline_banks_qwen3_20261209"
OUT_B = REPO / "runs/acl2027_mainline_experiment_b_qwen3_20261209"


def tokenizers() -> dict:
    toks = load_panel_tokenizers(REPO, json.loads(FROZEN.read_text()))
    for m in json.loads(EXTENDED.read_text())["models"]:
        toks[m["analysis_id"]] = AutoTokenizer.from_pretrained(
            m["local_path"], local_files_only=True, use_fast=True, trust_remote_code=True)
    return toks


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    toks = tokenizers()
    print("tokenizers:", sorted(toks))
    if which == "A":
        audit = A.build(REPO, OUT_A, FROZEN, CORPUS, tokenizers=toks)
    elif which == "B":
        audit = B.build(REPO, OUT_B, FROZEN, CORPUS, tokenizers=toks)
    else:
        raise SystemExit("usage: A | B")
    print(json.dumps({k: audit.get(k) for k in ("status", "row_count", "all_checks_pass")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
