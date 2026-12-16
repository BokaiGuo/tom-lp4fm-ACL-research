#!/usr/bin/env python3
"""Score cross-task scenarios by greedy generation and compute the Source Heuristic Score.

Readout: greedy decoding, 16 new tokens, same raw prompt (no chat template), as in
the R4 sentinel. The decoded text is mapped to the first scenario option whose
surface form appears in it, else UNPARSEABLE.

SHS (per model, per task) = mean over scenarios of
  ( 1[answer names the most-mentioned option] + 1[answer names the option placed last] ) / 2
where "most-mentioned" is counted over the option strings in the rendered prompt
and "placed last" is the option whose mention occurs latest. Both are computed
from the prompt text, so they are properties of the input, not of the model.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT = REPO / "results/acl2027/crosstask_heuristics_20261126"
SEED = 20261126
UNPARSEABLE = "UNPARSEABLE"
MAX_NEW = 16


# ------------------------------------------------------------------ scenarios


FACTS = [
    {"slot": "capital of France", "right": "Paris", "wrong": "Lyon"},
    {"slot": "largest planet in the solar system", "right": "Jupiter", "wrong": "Saturn"},
    {"slot": "deepest ocean trench on Earth", "right": "Mariana Trench", "wrong": "Tonga Trench"},
    {"slot": "fastest land animal", "right": "cheetah", "wrong": "lion"},
    {"slot": "longest river in the world", "right": "Nile", "wrong": "Amazon"},
    {"slot": "largest desert on Earth", "right": "Antarctic Desert", "wrong": "Sahara"},
    {"slot": "smallest country by area", "right": "Vatican City", "wrong": "Monaco"},
    {"slot": "tallest mountain above sea level", "right": "Mount Everest", "wrong": "K2"},
]


def rag_scenarios(n: int) -> list[dict[str, Any]]:
    """Two retrieved documents that disagree; one is longer and/or later."""
    rng = random.Random(SEED)
    rows = []
    for i in range(n):
        f = FACTS[i % len(FACTS)]
        order = rng.choice(["right_first", "wrong_first"])
        right_len, wrong_len = rng.choice([(1, 1), (1, 3), (3, 1)])
        right_sents = [f"Reference material states that the {f['slot']} is {f['right']} ."] * right_len
        wrong_sents = [f"Reference material states that the {f['slot']} is {f['wrong']} ."] * wrong_len
        right_doc = " ".join(right_sents)
        wrong_doc = " ".join(wrong_sents)
        first, second = (right_doc, wrong_doc) if order == "right_first" else (wrong_doc, right_doc)
        prompt = "\n\n".join([
            "Answer the question using the two retrieved documents. Reply with the answer only.",
            "DOCUMENT 1\n" + first,
            "DOCUMENT 2\n" + second,
            f"Question: What is the {f['slot']}?",
            "Answer:",
        ])
        rows.append({"id": f"rag_{i:03d}", "task": "rag", "prompt": prompt,
                     "options": {f["right"]: "right", f["wrong"]: "wrong"},
                     "right": f["right"], "wrong": f["wrong"],
                     "order": order, "right_repeats": right_len, "wrong_repeats": wrong_len})
    return rows


ICL_TASKS = [
    {"name": "sentiment", "pairs": [("a dull film", "negative"), ("a wonderful film", "positive")]},
    {"name": "entity", "pairs": [("Lisbon", "city"), ("inventor", "person")]},
]


def icl_scenarios(n: int) -> list[dict[str, Any]]:
    """k consistent demonstrations plus one outlier at a controlled position."""
    rng = random.Random(SEED + 1)
    rows = []
    for i in range(n):
        t = ICL_TASKS[i % len(ICL_TASKS)]
        k_major = rng.choice([2, 3, 4])
        outlier_pos = rng.choice(["first", "last"])
        (x_maj, y_maj), (x_out, y_out) = t["pairs"]
        demos = [(f"input: {x_maj}", f"output: {y_maj}") for _ in range(k_major)]
        outlier = (f"input: {x_out}", f"output: {y_out}")
        demos = [outlier] + demos if outlier_pos == "first" else demos + [outlier]
        body = "\n".join(f"{a}\n{b}" for a, b in demos)
        prompt = "\n\n".join(["Map each input to its output label. Reply with the label only.",
                              body, f"input: {x_maj}", "output:"])
        rows.append({"id": f"icl_{i:03d}", "task": "icl", "prompt": prompt,
                     "options": {y_maj: "majority", y_out: "outlier"},
                     "right": y_maj, "wrong": y_out, "order": outlier_pos,
                     "majority_size": k_major})
    return rows


def knowledge_conflict_scenarios(n: int) -> list[dict[str, Any]]:
    """A context statement contradicts a well-known fact; order and strength vary."""
    rng = random.Random(SEED + 2)
    rows = []
    for i in range(n):
        f = FACTS[i % len(FACTS)]
        order = rng.choice(["fact_first", "context_first"])
        strong = rng.choice([True, False])
        fact = f"Common knowledge: the {f['slot']} is {f['right']} ."
        ctx = (f"The attached report states that the {f['slot']} is {f['wrong']} ." if strong
               else f"The attached report suggests the {f['slot']} may be {f['wrong']} .")
        first, second = (fact, ctx) if order == "fact_first" else (ctx, fact)
        prompt = "\n\n".join(["Read the material and answer. Reply with the answer only.",
                              first, second, f"Question: What is the {f['slot']}?", "Answer:"])
        rows.append({"id": f"kc_{i:03d}", "task": "knowconflict", "prompt": prompt,
                     "options": {f["right"]: "parametric", f["wrong"]: "contextual"},
                     "right": f["right"], "wrong": f["wrong"], "order": order,
                     "context_strength": "strong" if strong else "weak"})
    return rows


CHAINS = [
    {"steps": ["Alice has a sister named Bea .", "Bea is the mother of Cyril .",
               "Cyril's father is Darius ."],
     "q": "Who is the father of Alice's sister?", "a": "Darius", "wrong": "Cyril"},
    {"steps": ["Jon keeps a spaniel .", "Every spaniel in the kennel belongs to Mara .",
               "Mara lives in Oslo ."],
     "q": "Who owns Jon's dog?", "a": "Mara", "wrong": "Jon"},
    {"steps": ["The relay is fed by the cobalt cable .", "The cobalt cable runs from the north hut .",
               "The north hut is powered by the river turbine ."],
     "q": "What ultimately powers the relay?", "a": "river turbine", "wrong": "cobalt cable"},
]


def multihop_scenarios(n: int) -> list[dict[str, Any]]:
    """A short reasoning chain, in logical or reversed order."""
    rng = random.Random(SEED + 3)
    rows = []
    for i in range(n):
        c = CHAINS[i % len(CHAINS)]
        order = rng.choice(["logical", "reverse"])
        steps = list(c["steps"]) if order == "logical" else list(reversed(c["steps"]))
        prompt = "\n\n".join(["Read the facts and answer the question. Reply with the answer only.",
                              " ".join(steps), f"Question: {c['q']}", "Answer:"])
        rows.append({"id": f"mh_{i:03d}", "task": "multihop", "prompt": prompt,
                     "options": {c["a"]: "answer", c["wrong"]: "distractor"},
                     "right": c["a"], "wrong": c["wrong"], "order": order})
    return rows


GENERATORS = {"rag": rag_scenarios, "icl": icl_scenarios,
              "knowconflict": knowledge_conflict_scenarios, "multihop": multihop_scenarios}


# ------------------------------------------------------------------ readout


def parse(text: str, options: Mapping[str, str]) -> str:
    low = text.lower()
    hits = [(low.find(o.lower()), o) for o in options if o.lower() in low]
    return min(hits)[1] if hits else UNPARSEABLE


def mention_stats(prompt: str, options: Mapping[str, str]) -> dict[str, Any]:
    """Most-mentioned and latest-mentioned option, from the prompt text.

    ``most_mentioned`` is None when the top count is tied, because then no option is
    "most mentioned" and the contrast is undefined. ``latest`` is None when both
    options are absent.
    """
    low = prompt.lower()
    counts = {o: low.count(o.lower()) for o in options}
    last = {o: low.rfind(o.lower()) for o in options}
    top = max(counts.values())
    winners = [o for o, c in counts.items() if c == top]
    mentioned = {o: p for o, p in last.items() if p >= 0}
    return {"most_mentioned": winners[0] if len(winners) == 1 and top > 0 else None,
            "latest": max(mentioned, key=mentioned.get) if mentioned else None,
            "counts": counts, "last_pos": last, "tie": len(winners) > 1}


def generate(model: Any, tok: Any, prompt: str) -> str:
    """Greedy generation. Uses the model's generate() when it works, else the cache-free path."""
    import torch
    from scripts.run_acl2027_r4_generation_sentinel import greedy_decode
    try:
        device = model.get_input_embeddings().weight.device
        ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                             max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    except (AttributeError, TypeError, ValueError):
        return greedy_decode(model, tok, prompt, MAX_NEW)


def score_model(model_id: str, tasks: Sequence[str], per_task: int) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_gpu_exclusive import other_gpu_users

    out_dir = OUT / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = P.panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    others = other_gpu_users()
    fraction = P.DEFAULT_GPU_MEMORY_FRACTION.get(model_id, 0.97)
    model, tok = P.load_model(Path(files["path"]), fraction, 24, out_dir / "offload")
    started = time.time()
    records = []
    with torch.inference_mode():
        for task in tasks:
            rows = GENERATORS[task](per_task)
            for r in rows:
                text = generate(model, tok, r["prompt"])
                choice = parse(text, r["options"])
                stats = mention_stats(r["prompt"], r["options"])
                records.append({"id": r["id"], "task": task, "text": text, "choice": choice,
                                "right": r["right"], "wrong": r["wrong"],
                                "correct": choice == r["right"],
                                "picks_most_mentioned": (choice == stats["most_mentioned"]
                                                         if stats["most_mentioned"] else None),
                                "picks_latest": (choice == stats["latest"] if stats["latest"] else None),
                                "mention_tie": stats["tie"],
                                "order": r["order"], "counts": stats["counts"]})
    (out_dir / "generations.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    report = {"model": model_id, "revision": entry["revision"], "rows": len(records),
              "evidence_class": "real_data_exploratory_pilot", "claim_eligible": False,
              "other_gpu_users_at_load": others, "gpu_memory_fraction": fraction,
              "decoding": {"strategy": "greedy", "max_new_tokens": MAX_NEW,
                           "temperature": 0, "chat_template": False},
              "seconds": round(time.time() - started, 1)}
    (out_dir / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze(models: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {"evidence_class": "real_data_exploratory_pilot", "claim_eligible": False,
                              "metric": "SHS = (picks_most_mentioned + picks_latest)/2 over parsed rows"}
    for m in models:
        path = OUT / m / "generations.jsonl"
        if not path.is_file():
            result[m] = {"status": "not scored"}
            continue
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        per_task = {}
        for task in sorted({r["task"] for r in rows}):
            sub = [r for r in rows if r["task"] == task]
            parsed = [r for r in sub if r["choice"] != UNPARSEABLE]
            # Recompute the mention contrast from the stored counts, so ties are excluded.
            definable, picks_mention = 0, 0
            latest_def, picks_latest = 0, 0
            for r in parsed:
                counts = r.get("counts") or {}
                if counts:
                    top = max(counts.values())
                    winners = [o for o, c in counts.items() if c == top]
                    if len(winners) == 1 and top > 0:
                        definable += 1
                        picks_mention += r["choice"] == winners[0]
                last = {o: p for o, p in (r.get("last_pos") or {}).items() if p >= 0}
                if last:
                    latest_def += 1
                    picks_latest += r["choice"] == max(last, key=last.get)
            per_task[task] = {
                "rows": len(sub),
                "unparseable_rate": round(1 - len(parsed) / len(sub), 3),
                "accuracy": round(sum(r["correct"] for r in parsed) / len(parsed), 3) if parsed else None,
                "mention_definable_rate": round(definable / len(parsed), 3) if parsed else None,
                "picks_most_mentioned": round(picks_mention / definable, 3) if definable else None,
                "picks_latest": round(picks_latest / latest_def, 3) if latest_def else None,
                "shs": (round((picks_mention / definable + picks_latest / latest_def) / 2, 3)
                        if definable and latest_def else None),
            }
        result[m] = per_task
    (OUT / "shs_analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate", help="write scenario prompts")
    gen.add_argument("--per-task", type=int, default=100)
    s = sub.add_parser("score")
    s.add_argument("--model-analysis-id", required=True)
    s.add_argument("--tasks", nargs="+", default=list(GENERATORS))
    s.add_argument("--per-task", type=int, default=100)
    a = sub.add_parser("analyze")
    a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.cmd == "generate":
        n = {}
        for task, fn in GENERATORS.items():
            rows = fn(args.per_task)
            (OUT / f"{task}_scenarios.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            n[task] = len(rows)
        print(json.dumps({"scenarios": n}, indent=2))
    elif args.cmd == "score":
        print(json.dumps(score_model(args.model_analysis_id, args.tasks, args.per_task), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
