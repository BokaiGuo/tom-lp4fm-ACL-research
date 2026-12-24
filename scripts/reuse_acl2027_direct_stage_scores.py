#!/usr/bin/env python3
"""Reuse identical main-pilot generations for the diagnostic direct-answer arm.

This avoids spending an extra decode on byte-identical prompts. The helper
requires prompt text, aliases, and model provenance to match and emits a
row-ID-rebound score with explicit source hashes.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any

import score_acl2027_dual_person_ownership as scoring


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reuse(diag_prompts: list[dict[str, Any]], main_prompts: list[dict[str, Any]],
          main_scores: list[dict[str, Any]], main_score_path: Path) -> list[dict[str, Any]]:
    mp, ms = ({r["row_id"]: r for r in rows} for rows in (main_prompts, main_scores))
    out = []
    for row in diag_prompts:
        if row.get("stage") != "direct_answer":
            continue
        source_id = row["row_id"].rsplit("|direct_answer", 1)[0]
        if source_id not in mp or source_id not in ms:
            raise ValueError(f"main-pilot source missing: {source_id}")
        source_prompt, source_score = mp[source_id], ms[source_id]
        if source_prompt["prompt"] != row["prompt"]:
            raise ValueError(f"direct-answer prompt is not identical: {row['row_id']}")
        if source_prompt["answer_aliases"] != row["answer_aliases"]:
            raise ValueError(f"direct-answer lexicon differs: {row['row_id']}")
        generated = source_score.get("generated_text")
        if generated is None:
            raise ValueError(f"source score lacks raw generation: {source_id}")
        mapped = scoring.map_first_line(generated, row["answer_aliases"],
                                        bool(source_score.get("truncated", False)))
        out.append({**source_score, **mapped, "row_id": row["row_id"],
                    "reused_from_main": {"source_row_id": source_id,
                                         "source_score_file_sha256": sha(main_score_path)}})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnostic-prompts", type=Path, required=True)
    ap.add_argument("--main-run-dir", type=Path, required=True)
    ap.add_argument("--main-scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = reuse(read(args.diagnostic_prompts), read(args.main_run_dir / "prompts.jsonl"),
                 read(args.main_scores), args.main_scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                           encoding="utf-8")
    print(json.dumps({"rows_reused": len(rows), "source_sha256": sha(args.main_scores),
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
