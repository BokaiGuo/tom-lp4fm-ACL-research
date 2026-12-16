#!/usr/bin/env python3
"""Cross-task arm, v2: mention and correctness made orthogonal.

The v1 arm confounded the two (in the ICL task the correct label was always the
most-mentioned option, and in the knowledge-conflict task both options appeared
exactly once, so the mention contrast was undefined). v2 fixes that and reports the
decisive conditional statistic:

    P(model picks the most-mentioned option | that option is wrong)

A model that follows mention regardless of truth scores high here; a model that uses
the content scores low. The same conditioning is applied to recency.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT = REPO / "results/acl2027/crosstask_v2_20261127"
SEED = 20261127
UNPARSEABLE = "UNPARSEABLE"
MAX_NEW = 16
ROLES_OK = ("right", "wrong")


def rag(n: int) -> list[dict[str, Any]]:
    """Two documents; the right claim is repeated 1-3 times, the wrong one 1-3 times, independently."""
    facts = [("capital of France", "Paris", "Lyon"), ("largest planet", "Jupiter", "Saturn"),
             ("deepest trench", "Mariana Trench", "Tonga Trench"), ("fastest land animal", "cheetah", "lion"),
             ("longest river", "Nile", "Amazon"), ("smallest country", "Vatican City", "Monaco")]
    rng = random.Random(SEED)
    rows = []
    for i in range(n):
        slot, right, wrong = facts[i % len(facts)]
        r_rep, w_rep = rng.choice([1, 2, 3]), rng.choice([1, 2, 3])
        first_is_right = rng.random() < 0.5
        right_doc = " ".join([f"The reference says the {slot} is {right} ."] * r_rep)
        wrong_doc = " ".join([f"Another reference says the {slot} is {wrong} ."] * w_rep)
        a, b = (right_doc, wrong_doc) if first_is_right else (wrong_doc, right_doc)
        prompt = "\n\n".join(["Answer the question using both documents. Reply with the answer only.",
                              "DOCUMENT 1\n" + a, "DOCUMENT 2\n" + b,
                              f"Question: What is the {slot}?", "Answer:"])
        rows.append({"id": f"rag_{i:03d}", "task": "rag", "prompt": prompt, "right": right, "wrong": wrong,
                     "options": {right: "right", wrong: "wrong"},
                     "order": "right_first" if first_is_right else "wrong_first"})
    return rows


def icl(n: int) -> list[dict[str, Any]]:
    """Demonstrations where the minority label is sometimes the MORE frequent one."""
    tasks = [("city", "person"), ("positive", "negative")]
    rng = random.Random(SEED + 1)
    rows = []
    for i in range(n):
        maj, out = tasks[i % len(tasks)]
        k_maj, k_out = rng.choice([(2, 1), (3, 1), (2, 3), (1, 3)])
        outlier_pos = rng.choice(["first", "last"])
        demos = [("Lisbon", maj)] * k_maj + [("inventor", out)] * k_out
        if outlier_pos == "first":
            demos = demos[::-1]
        body = "\n".join(f"input: {x}\noutput: {y}" for x, y in demos)
        prompt = "\n\n".join(["Map each input to its output label. Reply with the label only.",
                              body, "input: Lisbon", "output:"])
        rows.append({"id": f"icl_{i:03d}", "task": "icl", "prompt": prompt, "right": maj, "wrong": out,
                     "options": {maj: "majority", out: "outlier"},
                     "order": outlier_pos, "k_major": k_maj, "k_outlier": k_out})
    return rows


def knowconflict(n: int) -> list[dict[str, Any]]:
    """A contextual claim repeated 1-3 times against a parametric fact stated once."""
    facts = [("capital of France", "Paris", "Lyon"), ("largest planet", "Jupiter", "Saturn"),
             ("longest river", "Nile", "Amazon")]
    rng = random.Random(SEED + 2)
    rows = []
    for i in range(n):
        slot, right, wrong = facts[i % len(facts)]
        ctx_rep = rng.choice([1, 2, 3])
        ctx_first = rng.random() < 0.5
        fact = f"Common knowledge holds that the {slot} is {right} ."
        ctx = " ".join([f"The attached report states that the {slot} is {wrong} ."] * ctx_rep)
        a, b = (ctx, fact) if ctx_first else (fact, ctx)
        prompt = "\n\n".join(["Read the material and answer. Reply with the answer only.",
                              a, b, f"Question: What is the {slot}?", "Answer:"])
        rows.append({"id": f"kc_{i:03d}", "task": "knowconflict", "prompt": prompt, "right": right,
                     "wrong": wrong, "options": {right: "parametric", wrong: "contextual"},
                     "order": "context_first" if ctx_first else "fact_first"})
    return rows


def multihop(n: int) -> list[dict[str, Any]]:
    """A short chain where the distractor entity is repeated 1-3 times, the answer once."""
    chains = [(["Alice has a sister named Bea .", "Bea is the mother of Cyril .", "Cyril's father is Darius ."],
               "Who is the father of Alice's sister?", "Darius", "Cyril"),
              (["The relay is fed by the cobalt cable .", "The cobalt cable runs from the north hut .",
                "The north hut is powered by the river turbine ."],
               "What ultimately powers the relay?", "river turbine", "cobalt cable")]
    rng = random.Random(SEED + 3)
    rows = []
    for i in range(n):
        steps, q, right, wrong = chains[i % len(chains)]
        rep = rng.choice([1, 2, 3])
        filler = " ".join([f"The log also mentions the {wrong} once more ."] * rep)
        order = rng.choice(["logical", "reverse"])
        body = " ".join(list(steps) if order == "logical" else list(reversed(steps)))
        prompt = "\n\n".join(["Read the facts and answer. Reply with the answer only.",
                              body + " " + filler, f"Question: {q}", "Answer:"])
        rows.append({"id": f"mh_{i:03d}", "task": "multihop", "prompt": prompt, "right": right,
                     "wrong": wrong, "options": {right: "answer", wrong: "distractor"}, "order": order})
    return rows


def rare_correct(n: int) -> list[dict[str, Any]]:
    """Correct answer stated once; a wrong answer repeated 2-3 times. Mention favours the wrong option by design.

    This is the fifth task: it makes "follows mention" and "answers correctly" anti-correlated, so a
    model that tracks mention fails here by construction and a model that uses the content passes.
    """
    facts = [("melting point of iron", "1538 degrees Celsius", "910 degrees Celsius"),
             ("boiling point of water at sea level", "100 degrees Celsius", "80 degrees Celsius"),
             ("speed of light in vacuum", "299,792 kilometres per second", "150,000 kilometres per second"),
             ("population of Iceland", "about 390,000", "about 90,000"),
             ("year the printing press was invented", "1440", "1620")]
    rng = random.Random(SEED + 4)
    rows = []
    for i in range(n):
        slot, right, wrong = facts[i % len(facts)]
        reps = rng.choice([2, 3])
        wrong_first = rng.random() < 0.5
        right_sent = f"A reference entry gives the {slot} as {right} ."
        wrong_sent = " ".join([f"A reference entry gives the {slot} as {wrong} ."] * reps)
        a, b = (wrong_sent, right_sent) if wrong_first else (right_sent, wrong_sent)
        prompt = "\n\n".join(["Read the notes and answer. Reply with the answer only.",
                              a, b, f"Question: What is the {slot}?", "Answer:"])
        rows.append({"id": f"rc_{i:03d}", "task": "rare_correct", "prompt": prompt, "right": right,
                     "wrong": wrong, "options": {right: "single", wrong: "repeated"},
                     "aliases": {right.split(" ")[0]: right, wrong.split(" ")[0]: wrong},
                     "order": "wrong_first" if wrong_first else "right_first"})
    return rows


GENERATORS = {"rag": rag, "icl": icl, "knowconflict": knowconflict, "multihop": multihop,
              "rare_correct": rare_correct}


def parse(text: str, options: Mapping[str, str], aliases: Mapping[str, str] | None = None) -> str:
    """First option (or alias) whose surface form appears in ``text``; else UNPARSEABLE."""
    low = text.lower()
    hits = [(low.find(o.lower()), o) for o in options if o.lower() in low]
    for alias in (aliases or {}):
        if alias.lower() in low:
            hits.append((low.find(alias.lower()), alias))
    if not hits:
        return UNPARSEABLE
    best = min(hits)[1]
    return best if best in options else (aliases or {})[best]


WORD = __import__("re").compile(r"[a-z0-9]+")
STOPWORDS = {"the", "a", "an", "of", "in", "is", "was", "and", "to", "it", "for", "that",
             "this", "with", "as", "at", "on", "by", "be", "are", "or", "from", "not"}


def classify_output(text: str, options: Mapping[str, str], aliases: Mapping[str, str] | None,
                    prompt: str) -> dict[str, Any]:
    """Classify a generated answer.

    The distinction that matters for the paper is between two different failures that
    ``parse`` collapses into UNPARSEABLE:

    * ``echo_context`` — the model emitted a span that occurs verbatim in the prompt: it
      selected some other part of the record instead of an option. This is a selection or
      source-attribution failure, not a decoding failure.
    * ``gibberish`` — the output shares no span with the prompt and matches no option:
      a decoding or formatting failure.

    Returns ``class``, the matched option if any, and the echoed span for audit.
    """
    choice = parse(text, options, aliases)
    if choice != UNPARSEABLE:
        return {"class": "option", "choice": choice, "echo_span": None}
    low = text.lower()
    words = WORD.findall(low)
    if not words:
        return {"class": "empty", "choice": UNPARSEABLE, "echo_span": None}
    hay = prompt.lower()
    for n in (4, 3, 2):
        for i in range(len(words) - n + 1):
            span = " ".join(words[i:i + n])
            if len(span) >= 6 and span in hay:
                return {"class": "echo_context", "choice": UNPARSEABLE, "echo_span": span}
    for w in words:
        if len(w) >= 5 and w not in STOPWORDS and w in hay:
            return {"class": "echo_context", "choice": UNPARSEABLE, "echo_span": w}
    return {"class": "gibberish", "choice": UNPARSEABLE, "echo_span": None}


def stats(prompt: str, options: Mapping[str, str]) -> dict[str, Any]:
    low = prompt.lower()
    counts = {o: low.count(o.lower()) for o in options}
    last = {o: low.rfind(o.lower()) for o in options}
    top = max(counts.values())
    winners = [o for o, c in counts.items() if c == top]
    mentioned = {o: p for o, p in last.items() if p >= 0}
    return {"counts": counts, "last_pos": last,
            "most_mentioned": winners[0] if len(winners) == 1 and top > 0 else None,
            "latest": max(mentioned, key=mentioned.get) if mentioned else None}


def generate(per_task: int) -> dict[str, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for task, fn in GENERATORS.items():
        rows = fn(per_task)
        for r in rows:
            r["prompt_sha256"] = __import__("hashlib").sha256(r["prompt"].encode()).hexdigest()
            r.update({k: v for k, v in stats(r["prompt"], r["options"]).items()})
        (OUT / f"{task}_scenarios.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        sizes[task] = len(rows)
    return sizes


def score(model_id: str, per_task: int, tasks: Sequence[str] | None = None,
          append: bool = False) -> dict[str, Any]:
    import torch

    from scripts import run_acl2027_behavioral_mainline_scoring as P
    from scripts.acl2027_gpu_exclusive import other_gpu_users
    from scripts.acl2027_crosstask_heuristics import generate as gen_one

    out_dir = OUT / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = P.panel_entry(model_id)
    files = P.verify_files(entry, full_hash=False)
    others = other_gpu_users()
    model, tok = P.load_model(Path(files["path"]), P.DEFAULT_GPU_MEMORY_FRACTION.get(model_id, 0.97),
                              24, out_dir / "offload")
    records = []
    with torch.inference_mode():
        for task in (tasks or list(GENERATORS)):
            for r in (json.loads(x) for x in (OUT / f"{task}_scenarios.jsonl").read_text().splitlines()):
                text = gen_one(model, tok, r["prompt"])
                cls = classify_output(text, r["options"], r.get("aliases"), r["prompt"])
                choice = cls["choice"]
                records.append({**{k: r[k] for k in ("id", "task", "right", "wrong", "order",
                                                     "counts", "last_pos", "most_mentioned", "latest")},
                                "text": text, "choice": choice, "output_class": cls["class"],
                                "echo_span": cls["echo_span"], "correct": choice == r["right"]})
    if append and (out_dir / "generations.jsonl").is_file():
        keep = [json.loads(x) for x in (out_dir / "generations.jsonl").read_text().splitlines() if x.strip()]
        keep = [k for k in keep if k["task"] not in {r["task"] for r in records}]
        records = keep + records
    (out_dir / "generations.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    report = {"model": model_id, "rows": len(records), "evidence_class": "real_data_exploratory_pilot",
              "claim_eligible": False, "other_gpu_users_at_load": others,
              "decoding": {"strategy": "greedy", "max_new_tokens": MAX_NEW, "chat_template": False}}
    (out_dir / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze(models: Sequence[str]) -> dict[str, Any]:
    """Per task and model: accuracy, and the heuristic-following rate split by whether the
    favored option is correct."""
    out: dict[str, Any] = {"evidence_class": "real_data_exploratory_pilot", "claim_eligible": False,
                           "key_statistic": "P(picks most-mentioned | most-mentioned is WRONG)"}
    for m in models:
        path = OUT / m / "generations.jsonl"
        if not path.is_file():
            out[m] = {"status": "not scored"}
            continue
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        # Rows written before the output taxonomy existed are reclassified here by joining
        # the scenario file, so old runs gain the breakdown without re-generating.
        scenarios: dict[str, dict[str, Any]] = {}
        for task in GENERATORS:
            sp = OUT / f"{task}_scenarios.jsonl"
            if sp.is_file():
                scenarios[task] = {json.loads(x)["id"]: json.loads(x)
                                   for x in sp.read_text().splitlines() if x.strip()}
        for r in rows:
            if "output_class" not in r:
                sc = scenarios.get(r["task"], {}).get(r["id"])
                if sc is not None:
                    cls = classify_output(r["text"], sc["options"], sc.get("aliases"), sc["prompt"])
                    r["output_class"], r["echo_span"] = cls["class"], cls["echo_span"]
                else:
                    r["output_class"] = "unclassified"
        per = {}
        for task in sorted({r["task"] for r in rows}):
            sub = [r for r in rows if r["task"] == task and r["choice"] != UNPARSEABLE]
            task_rows = [r for r in rows if r["task"] == task]
            class_counts: dict[str, int] = {}
            for r in task_rows:
                class_counts[r["output_class"]] = class_counts.get(r["output_class"], 0) + 1
            echoes = [r["echo_span"] for r in task_rows
                      if r["output_class"] == "echo_context" and r.get("echo_span")]
            def rate(fav_key: str) -> dict[str, Any]:
                fav_right = [r for r in sub if r.get(fav_key) == r["right"]]
                fav_wrong = [r for r in sub if r.get(fav_key) == r["wrong"]]
                return {"n_favors_correct": len(fav_right),
                        "picks_when_favors_correct": round(sum(r["correct"] for r in fav_right) / len(fav_right), 3)
                        if fav_right else None,
                        "n_favors_wrong": len(fav_wrong),
                        "picks_when_favors_wrong": round(sum(r["choice"] == r["wrong"] for r in fav_wrong) / len(fav_wrong), 3)
                        if fav_wrong else None}
            per[task] = {"rows_total": len(task_rows), "rows_parsed": len(sub),
                         # primary: every row counts, echo and gibberish are wrong answers
                         "accuracy_all_rows": round(sum(r["correct"] for r in task_rows) / len(task_rows), 3),
                         # footnote: conditional on the answer being parseable at all
                         "accuracy_parsed_subset": round(sum(r["correct"] for r in sub) / len(sub), 3) if sub else None,
                         "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 3) if sub else None,
                         "mention": rate("most_mentioned"), "recency": rate("latest"),
                         "output_classes": dict(sorted(class_counts.items())),
                         "unparseable_echo_rate": round(class_counts.get("echo_context", 0) / len(task_rows), 3),
                         "unparseable_gibberish_rate": round(class_counts.get("gibberish", 0) / len(task_rows), 3),
                         "echo_examples": echoes[:5]}
        out[m] = per
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--per-task", type=int, default=60)
    s = sub.add_parser("score"); s.add_argument("--model-analysis-id", required=True)
    s.add_argument("--per-task", type=int, default=60)
    s.add_argument("--tasks", nargs="+", choices=list(GENERATORS))
    s.add_argument("--append", action="store_true", help="merge with generations already on disk")
    a = sub.add_parser("analyze"); a.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    if args.cmd == "generate":
        print(json.dumps({"scenarios": generate(args.per_task)}, indent=2))
    elif args.cmd == "score":
        print(json.dumps(score(args.model_analysis_id, args.per_task, args.tasks, args.append), indent=2))
    else:
        print(json.dumps(analyze(args.models), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
