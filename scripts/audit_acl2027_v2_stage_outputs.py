"""CPU-only replay of the fixed v2 n30 pilot. Run from the repository root."""
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("runs/acl2027_ownership_stage_diagnostics_20261224_n30_v2")
MAIN = Path("runs/acl2027_same_answer_free_response_20261224_n30_v2")
OUT = Path("results/acl2027/stage_recheck_20261224/summary.json")
MODELS = ("olmo2-1b-base-stage-v2", "olmo2-1b-sft", "qwen3-8b-no-think")
R1, R2 = "owner_reading|r1", "owner_reading|r2"
ID, TIME, VALUE, DIRECT = "source_selection_id", "source_selection_time", "value_rendering", "direct_answer"
STAGES = (R1, R2, ID, TIME, VALUE, DIRECT)
SEED = 20261724


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    result = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            key = row["row_id"]
            require(key not in result, f"{path}: duplicate {key}")
            result[key] = row
    return result


def replay(line, aliases):
    hits = [a for a in aliases if re.search(rf"(?<!\w){re.escape(a)}(?!\w)", line, re.I)]
    if len(hits) == 1:
        return "mapped", hits[0]
    return ("ambiguous" if hits else "unmapped" if line else "empty"), None


def paired(values):
    # Exactly 12 person-cells per base; resample whole base blocks.
    blocks = [sum(v) for _, v in sorted(values.items())]
    rng = random.Random(SEED)
    samples = sorted(sum(rng.choices(blocks, k=30)) / 360 for _ in range(10000))
    return {"difference": sum(blocks)/360, "ci95": [samples[249], samples[9749]]}


def audit(model, prompts, labels, main_prompts):
    name = model.removesuffix("-stage-v2")
    source = MAIN / f"{name}_scores.jsonl"
    original = rows(source)
    source_hash = digest(source)
    path = ROOT / model / "all_stage_scores.jsonl"
    scores = rows(path)
    require(scores.keys() == prompts.keys(), f"{model}: incomplete or extra scores")
    identity = next(s["run_identity"] for k, s in scores.items() if not k.endswith(DIRECT))
    require(identity["model_id"] == model and identity["prompt_sha256"] == digest(ROOT / "prompts.jsonl")
            and identity["max_new_tokens"] == 32, f"{model}: unexpected run")
    counts = defaultdict(Counter)
    examples = Counter()
    cells = defaultdict(dict)
    main_hash = digest(MAIN / "prompts.jsonl")
    for key, p in prompts.items():
        s, gold, stage = scores[key], labels[key]["gold"], p["stage"]
        run = s["run_identity"]
        if stage == DIRECT:
            old = key.removesuffix("|direct_answer")
            require(s["reused_from_main"] == {"source_row_id": old, "source_score_file_sha256": source_hash}
                    and main_prompts[old]["prompt"] == p["prompt"]
                    and s == {**original[old], "row_id": key, "reused_from_main": s["reused_from_main"],
                              "answer_complete_on_first_line": original[old]["mapping_status"] == "mapped"}
                    and run["model_id"] == name and run["prompt_sha256"] == main_hash, key)
            for field in ("model_file_sha256", "max_new_tokens", "chat_template_sha256",
                          "dtype", "method", "disable_thinking"):
                require(run.get(field, False) == identity.get(field, False), f"{key}: {field}")
        else:
            require(run == identity, f"{key}: run drift")
        line = next((t.strip() for t in s["generated_text"].splitlines() if t.strip()), "")
        status, pred = replay(line, p["answer_aliases"])
        require((line, status, pred) == (s["first_nonempty_line"], s["mapping_status"], s["prediction"]), key)
        base, world, role, voice, probe = key.split("|", 4)
        cell = cells[base, world, voice, role]
        cell[probe] = pred == gold
        if stage == DIRECT:
            cell["mapped"] = pred is not None
        at_cap = s["generated_tokens"] == 32
        counts[stage].update(n=1, mapped=int(pred is not None), correct=int(pred == gold),
                             at_cap=int(at_cap), unresolved_at_cap=int(at_cap and pred is None))
        if stage == TIME:
            line2 = re.sub(r"(?<!\w)9:(0[1-4])(?!\w)", r"09:\1", line)
            _, relaxed = replay(line2, p["answer_aliases"])
            counts["time_allow_missing_zero"].update(n=1, mapped=int(relaxed is not None),
                                                      correct=int(relaxed == gold))
            cell["relaxed"] = relaxed == gold
            if pred is None:
                examples[line] += 1

    repeats, joint = Counter(), Counter()
    distinct = set()
    cross = {key: Counter() for key in ("id", "time", "both", "relaxed")}
    delta = defaultdict(list)
    delta_relaxed = defaultdict(list)
    source = Counter()
    for (base, world, voice, role), c in cells.items():
        if role == "F":
            j = cells[base, world, voice, "J"]
            for probe in (R1, R2):
                fkey, jkey = [f"{base}|{world}|{r}|{voice}|{probe}" for r in "FJ"]
                require(prompts[fkey]["prompt"] == prompts[jkey]["prompt"]
                        and labels[fkey]["gold"] == labels[jkey]["gold"], fkey)
                distinct.add(prompts[fkey]["prompt"])
                repeats.update(pairs=1, text_diff=int(scores[fkey]["generated_text"] != scores[jkey]["generated_text"]),
                               prediction_diff=int(scores[fkey]["prediction"] != scores[jkey]["prediction"]),
                               first_copy_correct=int(c[probe]), second_copy_correct=int(j[probe]))
            joint["n"] += 1
            joint["owner_both_records_first_copy"] += c[R1] and c[R2]
            joint["owner_both_records_both_copies"] += c[R1] and c[R2] and j[R1] and j[R2]
            for probe in (ID, TIME, VALUE, DIRECT, "relaxed", "mapped"):
                joint[probe] += c[probe] and j[probe]
            for probe in (ID, TIME):
                passed = all(v[p] for v in (c, j) for p in (R1, R2, probe, VALUE))
                outcome = ("correct" if c[DIRECT] and j[DIRECT] else
                           "wrong" if c["mapped"] and j["mapped"] else "unresolved")
                joint[f"{probe}_{'pass' if passed else 'fail'}_direct_{outcome}"] += 1
        delta[base].append(c[ID] - c[TIME])
        delta_relaxed[base].append(c[ID] - c["relaxed"])
        source[f"id{int(c[ID])}_time{int(c[TIME])}"] += 1
        outcome = "correct" if c[DIRECT] else "wrong" if c["mapped"] else "unresolved"
        for k, selection in (("id", c[ID]), ("time", c[TIME]), ("both", c[ID] and c[TIME]),
                             ("relaxed", c["relaxed"])):
            passed = c[R1] and c[R2] and c[VALUE] and selection
            cross[k][("pass_" if passed else "fail_") + outcome] += 1
    repeats["distinct_text"] = len(distinct)
    return dict(scores_sha256=digest(path), main_sha256=source_hash, counts=counts, owner_duplicates=repeats,
                two_person_joint_correct=joint, source_correctness=source, probes_vs_direct=cross,
                id_minus_time=paired(delta), id_minus_relaxed_time=paired(delta_relaxed),
                frequent_unmapped_time_first_lines=examples.most_common(5))


def main():
    hashes = {"prompts.jsonl": "b9187f982cab03ac4b90912024f1c90d9b9328f0f44a3769c32a64ef1775dc87",
              "labels.jsonl": "43225dad003acb8c2a78afcf3661dc2e741c228b9c1a02d9d04f48641019fcf4"}
    for file, expected in hashes.items():
        require(digest(ROOT / file) == expected, f"{file}: v2 hash mismatch")
    prompts, labels = rows(ROOT / "prompts.jsonl"), rows(ROOT / "labels.jsonl")
    bases = {p["base_id"] for p in prompts.values()}
    grid = {"|".join(k) for k in itertools.product(bases, "XYZ", "FJ", ("active", "passive"), STAGES)}
    require(len(bases) == 30 and prompts.keys() == labels.keys() == grid, "invalid v2 grid")
    main_prompts = rows(MAIN / "prompts.jsonl")
    results = {m: audit(m, prompts, labels, main_prompts) for m in MODELS}
    report = dict(input_sha256=hashes, models=results, bootstrap_seed=SEED, bootstrap_base_draws=10000,
                  notes=["Unresolved retained as not correct. Missing counter cells equal zero.",
                         "Pass requires both r1/r2 owner probes, specified source probe(s), and gold-ID rendering.",
                         "Separate prompts, not a causal pipeline. ID/time differ in wording and response format.",
                         "relaxed only restores an omitted leading zero. at_cap uses recorded generated_tokens."])
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
