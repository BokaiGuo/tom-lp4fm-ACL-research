#!/usr/bin/env python3
"""Generate behavior-only diagnostics for three ToM answer stages.

The stages use the same locker-photo worlds as the ownership pilot, but ask
separate questions about (1) record ownership, (2) the decisive source record,
and (3) rendering a named record's value.  These are fresh-context probes, so
the output is a behavioral localization rather than a claim about internal
activations or a causal trace.
"""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path
from typing import Any

import generate_acl2027_dual_person_ownership as base

STAGES = ("owner_reading", "source_selection_id", "source_selection_time",
          "value_rendering", "direct_answer")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def story_context(prompt: str) -> str:
    # Remove the original query and answer instruction while retaining all
    # event/source evidence. This keeps stage prompts comparable to the main
    # task and prevents the direct-answer query from leaking into diagnostics.
    return prompt.split("Question:", 1)[0].rstrip()


def make_rows(run_dir: Path, n_stories: int = 30) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prompts = read_jsonl(run_dir / "prompts.jsonl")
    labels = read_jsonl(run_dir / "labels.jsonl")
    pmap = {r["row_id"]: r for r in prompts}
    lmap = {r["row_id"]: r for r in labels}
    if not pmap or set(pmap) != set(lmap):
        raise ValueError("main prompt and label manifests are incomplete or misaligned")
    out_p, out_l = [], []
    for base_id in sorted({r["base_id"] for r in prompts if r["domain"] == "locker_photo"}):
        if int(base_id.rsplit("-", 1)[-1]) >= n_stories:
            continue
        for world in base.WORLDS:
            for role in base.ROLES:
                for voice in base.VOICES:
                    main_id = f"{base_id}|{world}|{role}|{voice}"
                    p, lab = pmap[main_id], lmap[main_id]
                    context = story_context(p["prompt"])
                    names = p["name_by_role"]
                    # Owner-reading: two independent records, so a failure can
                    # be assigned to role attribution rather than value lookup.
                    for record in ("r1", "r2"):
                        row_id = f"{base_id}|{world}|{role}|{voice}|owner_reading|{record}"
                        q = (f"{context}\nQuestion: Which person received record {record}? "
                             "Give only that person's name.\nAnswer:")
                        out_p.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                      "world": world, "query_role": role, "voice": voice,
                                      "stage": "owner_reading", "probe_record": record,
                                      "prompt": q, "answer_aliases": [names["F"], names["J"]]})
                        out_l.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                      "world": world, "query_role": role, "voice": voice,
                                      "stage": "owner_reading", "probe_record": record,
                                      "gold": names[lab["owner_by_record"][record]], "gold_role": lab["owner_by_record"][record]})

                    # Source selection: the question asks for the record ID,
                    # isolating source arbitration from value rendering.
                    row_id = f"{base_id}|{world}|{role}|{voice}|source_selection_id"
                    q = (f"{context}\nQuestion: Which record determines {names[role]}'s belief "
                         "about the parcel's location under the rule in the story? "
                         "Give only the record ID.\nAnswer:")
                    out_p.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "source_selection_id", "prompt": q,
                                  "answer_aliases": ["r1", "r2", "r3", "r4"]})
                    out_l.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "source_selection_id", "gold": lab["gold_record"],
                                  "gold_record": lab["gold_record"], "gold_role": role})

                    # Matched answer-interface control: report the selected
                    # source's timestamp instead of its arbitrary record ID.
                    times = {f"r{i}": f"09:{i:02d}" for i in range(1, 5)}
                    time_row_id = f"{base_id}|{world}|{role}|{voice}|source_selection_time"
                    tq = (f"{context}\nQuestion: At what time was the most recent photograph received by "
                          f"{names[role]} taken? Give the time only.\nAnswer:")
                    out_p.append({"row_id": time_row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "source_selection_time", "prompt": tq,
                                  "answer_aliases": list(times.values())})
                    out_l.append({"row_id": time_row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "source_selection_time", "gold": times[lab["gold_record"]],
                                  "gold_record": lab["gold_record"], "gold_role": role})

                    # Value rendering: explicitly name the gold source record.
                    # This removes source selection from the task and measures
                    # record-to-answer rendering on its own.
                    record = lab["gold_record"]
                    row_id = f"{base_id}|{world}|{role}|{voice}|value_rendering"
                    q = (f"{context}\nQuestion: What location label appears in record {record}? "
                         "Give only that location label, with no explanation.\nAnswer:")
                    out_p.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "value_rendering", "probe_record": record,
                                  "prompt": q, "answer_aliases": list(base.RECORD_VALUES["locker_photo"])})
                    out_l.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "value_rendering", "probe_record": record,
                                  "gold": lab["gold"], "gold_role": role})

                    # Reference outcome: the original ToM question combines
                    # source choice and value rendering in one free response.
                    row_id = f"{base_id}|{world}|{role}|{voice}|direct_answer"
                    out_p.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "direct_answer", "prompt": p["prompt"],
                                  "answer_aliases": list(base.RECORD_VALUES["locker_photo"])})
                    out_l.append({"row_id": row_id, "base_id": base_id, "domain": "locker_photo",
                                  "world": world, "query_role": role, "voice": voice,
                                  "stage": "direct_answer", "gold": lab["gold"],
                                  "gold_role": role})
    expected = n_stories * 3 * 2 * 2 * (2 + 1 + 1 + 1 + 1)
    if len(out_p) != expected or len(out_l) != expected:
        raise ValueError(f"diagnostic row mismatch: {len(out_p)}/{len(out_l)} != {expected}")
    if len({r["row_id"] for r in out_p}) != expected:
        raise ValueError("diagnostic row IDs are not unique")
    return out_p, out_l


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--n-stories", type=int, default=30)
    args = ap.parse_args()
    prompts, labels = make_rows(args.run_dir, args.n_stories)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pp, lp = args.output_dir / "prompts.jsonl", args.output_dir / "labels.jsonl"
    pp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in prompts), encoding="utf-8")
    lp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in labels), encoding="utf-8")
    manifest = {"prompt_sha256": digest(pp), "label_sha256": digest(lp), "n_stories": args.n_stories,
                "row_count": len(prompts), "stages": list(STAGES),
                "design": "fresh-context behavioral localization; no internal-state claim"}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
