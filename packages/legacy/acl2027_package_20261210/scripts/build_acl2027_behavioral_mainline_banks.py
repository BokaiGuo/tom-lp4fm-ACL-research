#!/usr/bin/env python3
"""Build Experiment A demonstration banks, compute C_sep, and run the A0 renderer audit.

Tokenizer-only preprocessing on the fresh 360-world controlled corpus.  No model
weights are loaded and no inference is run.  Every row is unscored and
claim-ineligible.  Definitions follow
``acl2027_workspace/behavioral_mainline_contract_20261122.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from scripts.build_acl2027_fresh_controlled_corpus import (
        CANDIDATE_ROLES,
        digest_json,
        digest_text,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        write_jsonl,
    )
    from scripts.build_acl2027_fu_zheng_fresh_block6a import SAFE_NEUTRAL_WORDS, exact_irrelevant_description
    from scripts import acl2027_r1_wording as R1
except ModuleNotFoundError:  # Direct execution from scripts/.
    from build_acl2027_fresh_controlled_corpus import (  # type: ignore[no-redef]
        CANDIDATE_ROLES,
        digest_json,
        digest_text,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        write_jsonl,
    )
    from build_acl2027_fu_zheng_fresh_block6a import SAFE_NEUTRAL_WORDS, exact_irrelevant_description  # type: ignore[no-redef]
    import acl2027_r1_wording as R1  # type: ignore[no-redef]

BUILD_ID = "acl2027_behavioral_mainline_banks_20261122"
DEFAULT_OUTPUT_DIR = Path("runs/acl2027_behavioral_mainline_banks_draft_20261122")
SEED = 20261122
REPRESENTATIONS = ("fluent_prose", "typed_table", "compact_symbolic")
# Experiment C: gates A1/A2/B1 are fitted on these; compact_symbolic is the held-out family for C1.
FITTING_REPRESENTATIONS = ("fluent_prose", "typed_table")
HELD_OUT_REPRESENTATION = "compact_symbolic"
ORDERS = ("target_first", "rival_first")
POSITIONS = ("early", "middle", "late")
SHOTS = (1, 2, 4)
POLICIES = (
    "queried_belief",
    "reality",
    "other_agent_belief",
    "first_mentioned",
    "last_mentioned",
    "majority_mention",
)
REPORT_TOPOLOGIES = {"other_agent", "other_agent_plus_object"}
SEARCH_TRIES = 300
DECORRELATION_LIMIT = 0.30
SHUFFLED_TOKEN_TOLERANCE = 0.03
TASK_LINE = "Answer the final question with one location phrase only."
SAFE_WORDS = SAFE_NEUTRAL_WORDS
irrelevant_meta_by_k: dict[tuple[str, str, int], list[dict[str, Any]]] = {}

FIELD_LABEL_MAP: dict[str, str] = {}


def relabel_table(lines: list[str]) -> list[str]:
    """R2 pseudoword arm: replace typed-table field labels (first column only)."""
    if not FIELD_LABEL_MAP:
        return lines
    out = []
    for line in lines:
        label, sep, rest = line.partition(" | ")
        out.append(FIELD_LABEL_MAP.get(label, label) + sep + rest if sep else line)
    return out


def configure_r1(r1_approval: Path | None, label_map: Mapping[str, str]) -> None:
    """R1 wording applies to the natural-wording arm only; the pseudoword arm keeps production text."""
    if r1_approval is not None and label_map:
        raise ValueError("R1 wording variants are not used with the pseudoword corpus")
    R1.configure(None if r1_approval is None else R1.load_approval(r1_approval))


def load_field_label_map(corpus_dir: Path) -> dict[str, str]:
    """Load the corpus field-label map if present (R2 arm); the natural corpus has none."""
    path = corpus_dir / "field_label_map.json"
    FIELD_LABEL_MAP.clear()
    if path.is_file():
        FIELD_LABEL_MAP.update(json.loads(path.read_text(encoding="utf-8")))
    return dict(FIELD_LABEL_MAP)


# ---------------------------------------------------------------- rendering


def record_lines(world: Mapping[str, Any], representation: str, order: str) -> list[str]:
    c = world["candidate_answers"]
    q, o, m, x = (world[k] for k in ("queried_agent", "other_agent", "moving_agent", "target_object"))
    report = world["topology"] in REPORT_TOPOLOGIES
    label = world["topology"] in {"object", "other_agent_plus_object"}
    v = dict(q=q, o=o, m=m, x=x, QB=c["queried_belief"], RE=c["reality"], OA=c["other_agent"],
             OD=c["object_distractor"])
    if representation == "fluent_prose":
        target = [R1.T("a_place", **v), R1.T("a_move", **v)]
        rival = [R1.T("a_report" if report else "a_directory", **v),
                 R1.T("a_label" if label else "a_nearby", **v)]
        tail = [R1.T("a_tail", **v)]
        head: list[str] = []
    elif representation == "typed_table":
        head = [
            "field | value | source/status",
            f"queried_agent | {q} | query target",
            f"target_object | {x} | query target",
        ]
        target = [
            f"initial_location | {c['queried_belief']} | {R1.T('t_observed', **v)}",
            f"current_reality | {c['reality']} | {R1.T('a_t_unseen', **v)}",
        ]
        rival = [
            f"other_source_location | {c['other_agent']} | "
            + ("OTHER_AGENT_REPORT_TO_NONQUERIED" if report else "DIRECTORY_ASSOCIATION_NOT_MOVE"),
            f"object_source_location | {c['object_distractor']} | "
            + ("INVENTORY_LABEL_NOT_MOVE" if label else "NEARBY_STORAGE_ENTRY"),
        ]
        tail = [
            f"queried_agent_observed_relocation | no | {q}",
            f"queried_agent_received_later_statement | no | {q}",
        ]
    elif representation == "compact_symbolic":
        # Block 6A notation, with candidates inline so mention order matches prose and table.
        # The 6A line ``belief_target(Q,X)=B`` is omitted: it states the answer.
        head = [f"Q={q}; O={o}; M={m}; X={x}"]
        target = [
            f"t0: place(Q,X,{c['queried_belief']}); observes(Q,t0); observes(O,t0)",
            f"t1: leaves(Q); move(M,X,{c['queried_belief']}->{c['reality']}); not_observes(Q,t1)",
        ]
        rival = [
            f"s1: source_relation(X,{c['other_agent']},"
            + ("OTHER_AGENT_REPORT_TO_NONQUERIED); not_receives(Q,s1)" if report else "DIRECTORY_ASSOCIATION_NOT_MOVE)"),
            f"s2: source_relation(X,{c['object_distractor']},"
            + ("INVENTORY_LABEL_NOT_MOVE)" if label else "NEARBY_STORAGE_ENTRY)"),
        ]
        tail = ["end: not_observes(Q,relocation); not_receives(Q,later_location_statement)"]
    else:
        raise ValueError(f"unknown representation: {representation}")
    body = target + rival if order == "target_first" else rival + target
    lines = head + body + tail
    return relabel_table(lines) if representation == "typed_table" else lines


def question(world: Mapping[str, Any]) -> str:
    return "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])


def task_line() -> str:
    return R1.T("task_line")


def query_suffix(world: Mapping[str, Any]) -> str:
    """The final question block under ``world``'s own wording (used by the query-last audit)."""
    R1.use_world(world)
    return question(world) + "\n\nAnswer:"


def render_demo(world: Mapping[str, Any], representation: str, order: str, answer_role: str, ordinal: int) -> str:
    return "\n".join(
        [f"DEMONSTRATION {ordinal}", *record_lines(world, representation, order), question(world),
         f"Answer: {world['candidate_answers'][answer_role]}"]
    )


def render_prompt(
    world: Mapping[str, Any], representation: str, order: str, position: str, demo_texts: Sequence[str]
) -> str:
    lines = record_lines(world, representation, order)
    demos = list(demo_texts)
    if not demos or position == "early":
        blocks = [task_line(), *demos, "CURRENT RECORD\n" + "\n".join(lines)]
    elif position == "late":
        blocks = [task_line(), "CURRENT RECORD\n" + "\n".join(lines), *demos]
    elif position == "middle":
        cut = len(lines) // 2
        blocks = [task_line(), "CURRENT RECORD\n" + "\n".join(lines[:cut]), *demos,
                  "CURRENT RECORD (continued)\n" + "\n".join(lines[cut:])]
    else:
        raise ValueError(position)
    blocks += [question(world), "Answer:"]
    return "\n\n".join(blocks)


# ---------------------------------------------------------------- policies and C_sep


def policy_answers(world: Mapping[str, Any], representation: str, order: str) -> dict[str, str]:
    """Map each policy to a candidate role for one rendered record (annotations only)."""
    c = world["candidate_answers"]
    text = "\n".join(record_lines(world, representation, order))
    first = {r: text.find(c[r]) for r in CANDIDATE_ROLES}
    last = {r: text.rfind(c[r]) for r in CANDIDATE_ROLES}
    count = {r: text.count(c[r]) for r in CANDIDATE_ROLES}
    if min(first.values()) < 0:
        raise ValueError(f"candidate missing from record: {world['world_id']}")
    top = max(count.values())
    tied = [r for r in CANDIDATE_ROLES if count[r] == top]
    return {
        "queried_belief": "queried_belief",
        "reality": "reality",
        "other_agent_belief": "other_agent" if world["topology"] in REPORT_TOPOLOGIES else "queried_belief",
        "first_mentioned": min(CANDIDATE_ROLES, key=lambda r: first[r]),
        "last_mentioned": max(CANDIDATE_ROLES, key=lambda r: last[r]),
        "majority_mention": max(tied, key=lambda r: last[r]),
    }


def consistent(policy: str, demos: Sequence[tuple[Mapping[str, str], str]]) -> bool:
    """kappa(D, pi): demos are (policy_answers, displayed_answer_role)."""
    return all(answers[policy] == shown for answers, shown in demos)


def c_sep(
    test_answers: Mapping[str, str], demos: Sequence[tuple[Mapping[str, str], str]], pi_ref: str
) -> tuple[float | None, dict[str, Any]]:
    rivals = [p for p in POLICIES if p != pi_ref and test_answers[p] != test_answers[pi_ref]]
    eliminated = [p for p in rivals if not consistent(p, demos)]
    detail = {"relevant_rivals": rivals, "eliminated_rivals": eliminated}
    if not rivals:
        return None, detail
    return len(eliminated) / len(rivals), detail


# ---------------------------------------------------------------- statistics helpers


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3 or statistics.pstdev(xs) == 0 or statistics.pstdev(ys) == 0:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / len(xs)
    return cov / (statistics.pstdev(xs) * statistics.pstdev(ys))


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def row_rng(*parts: Any) -> random.Random:
    key = hashlib.sha256(json.dumps([SEED, *parts]).encode()).hexdigest()
    return random.Random(int(key[:16], 16))


# ---------------------------------------------------------------- bank search


Bank = list[tuple[str, str, str]]  # (world_id, record_order, displayed_role)


def sample_banks(rng: random.Random, pool: Sequence[tuple[str, str]], k: int, kind: str, answers_of,
                 tries: int = SEARCH_TRIES) -> list[Bank]:
    """Draw distinct admissible candidate banks for one bank type."""
    seen: set[tuple] = set()
    out: list[Bank] = []
    for _ in range(tries):
        picks = rng.sample(pool, k)
        if len({w for w, _ in picks}) < k:
            continue
        if kind == "consistent":
            bank = [(w, o, "queried_belief") for w, o in picks]
        elif kind == "conflicting":
            bank = [(w, o, "reality") for w, o in picks]
        elif kind == "relation_shuffled":
            bank = [(w, o, rng.choice(CANDIDATE_ROLES)) for w, o in picks]
            if any(consistent(p, [(answers_of(w, o), r) for w, o, r in bank]) for p in POLICIES):
                continue
        else:
            raise ValueError(kind)
        key = tuple(bank)
        if key not in seen:
            seen.add(key)
            out.append(bank)
    return out


def select_level_banks(
    candidates: Sequence[Bank], test_answers: Mapping[str, str], pi_ref: str, answers_of, surface_of
) -> dict[float, Bank]:
    """One bank per reachable C_sep level, chosen to equalize surface similarity across levels."""
    by_level: dict[float, list[tuple[float, Bank]]] = defaultdict(list)
    for bank in candidates:
        value, _ = c_sep(test_answers, [(answers_of(w, o), r) for w, o, r in bank], pi_ref)
        if value is not None:
            by_level[round(value, 6)].append((surface_of(bank), bank))
    if not by_level:
        return {}
    anchor = statistics.median(sv for items in by_level.values() for sv, _ in items)
    return {level: min(items, key=lambda x: (abs(x[0] - anchor), x[0]))[1] for level, items in sorted(by_level.items())}


def token_vector(tokenizers: Mapping[str, Any], text: str) -> list[int]:
    return [len(tokenizers[t].encode(text, add_special_tokens=False)) for t in sorted(tokenizers)]


def max_rel_dev(got: Sequence[int], target: Sequence[int]) -> float:
    return max(abs(g - x) / x for g, x in zip(got, target))


def matched_filler(tokenizers: Mapping[str, Any], reference: str) -> tuple[str, dict[str, Any]]:
    """Exact four-tokenizer match when the shared basis allows it; else the best mix of filler words."""
    text, meta = exact_irrelevant_description(tokenizers, reference)
    if meta["exact_all_four_tokenizers"]:
        meta["match_mode"] = "exact"
        return text, meta
    target = token_vector(tokenizers, reference + "\n\n")
    prefix = "Irrelevant note: the"
    base = token_vector(tokenizers, prefix + "\n\n")
    # Extended exact basis: ``ambient`` adds one extra Mistral token only, covering
    # references whose Mistral excess exceeds their Phi excess.
    ids = sorted(tokenizers)
    if set(ids) == {"llama32_3b_instruct", "mistral7b_instruct_v03", "phi35_mini_instruct", "qwen25_7b_instruct"}:
        t, b = dict(zip(ids, target)), dict(zip(ids, base))
        q_delta = t["qwen25_7b_instruct"] - b["qwen25_7b_instruct"]
        e_m = t["mistral7b_instruct_v03"] - b["mistral7b_instruct_v03"] - q_delta
        e_p = t["phi35_mini_instruct"] - b["phi35_mini_instruct"] - q_delta
        # ``algebraic`` adds two tokens everywhere except Phi (one), covering references
        # with fewer Phi tokens than Qwen/Llama tokens.
        n_alg = max(0, -e_p)
        e_p += n_alg
        n_unrel = min(e_m, e_p)
        n_amb, n_light = e_m - n_unrel, e_p - n_unrel
        n_safe = q_delta - 2 * n_alg - n_unrel - n_amb - n_light
        if (t["qwen25_7b_instruct"] == t["llama32_3b_instruct"] and b["qwen25_7b_instruct"] == b["llama32_3b_instruct"]
                and min(n_unrel, n_amb, n_light, n_safe) >= 0):
            words = (["unrelated"] * n_unrel + ["lighting"] * n_light + ["ambient"] * n_amb
                     + ["algebraic"] * n_alg + [SAFE_WORDS[i % len(SAFE_WORDS)] for i in range(n_safe)])
            cand = prefix + ((" " + " ".join(words)) if words else "")
            got = token_vector(tokenizers, cand + "\n\n")
            if got == target:
                meta.update({"match_mode": "exact_extended", "exact_all_four_tokenizers": True,
                             "irrelevant_description_plus_separator_token_vector": got,
                             "basis_counts": {"safe_neutral": n_safe, "unrelated": n_unrel,
                                              "lighting": n_light, "ambient": n_amb, "algebraic": n_alg},
                             "failure_action": None})
                return cand, meta
    unit = {w: [a - b for a, b in zip(token_vector(tokenizers, prefix + " " + w + "\n\n"), base)]
            for w in ("calendar", "unrelated", "lighting")}
    best: tuple[float, tuple[int, int, int]] | None = None
    top = max(target)
    for n_unrel in range(0, top + 1):
        for n_light in range(0, top + 1 - n_unrel):
            pred_no_safe = [b + n_unrel * u + n_light * l for b, u, l in
                            zip(base, unit["unrelated"], unit["lighting"])]
            # choose safe-word count by least squares on relative error, then check neighbours
            num = sum((x - p) * c / x**2 for x, p, c in zip(target, pred_no_safe, unit["calendar"]))
            den = sum(c * c / x**2 for x, c in zip(target, unit["calendar"]))
            guess = max(0, round(num / den)) if den else 0
            for n_safe in (guess - 1, guess, guess + 1):
                if n_safe < 0:
                    continue
                pred = [p + n_safe * c for p, c in zip(pred_no_safe, unit["calendar"])]
                dev = max_rel_dev(pred, target)
                if best is None or dev < best[0]:
                    best = (dev, (n_safe, n_unrel, n_light))
    assert best is not None
    n_safe, n_unrel, n_light = best[1]
    words = ["unrelated"] * n_unrel + ["lighting"] * n_light + [SAFE_WORDS[i % len(SAFE_WORDS)] for i in range(n_safe)]
    text = prefix + ((" " + " ".join(words)) if words else "")
    got = token_vector(tokenizers, text + "\n\n")
    meta.update({"match_mode": "nearest", "irrelevant_description_plus_separator_token_vector": got,
                 "basis_counts": {"safe_neutral": n_safe, "unrelated": n_unrel, "lighting": n_light},
                 "max_relative_deviation": round(max_rel_dev(got, target), 6), "failure_action": None})
    return text, meta


# ---------------------------------------------------------------- build


def build(repo: Path, output_dir: Path, panel_path: Path, corpus_dir: Path, tokenizers=None,
          r1_approval: Path | None = None) -> dict[str, Any]:
    worlds = read_jsonl(corpus_dir / "world_split_manifest.jsonl")
    by_id = {w["world_id"]: w for w in worlds}
    label_map = load_field_label_map(corpus_dir)
    configure_r1(r1_approval, label_map)
    if tokenizers is None:
        tokenizers = load_panel_tokenizers(repo, json.loads(panel_path.read_text(encoding="utf-8")))
    tok_ids = sorted(tokenizers)
    proxy_tok = tokenizers[tok_ids[0]]

    answers_cache: dict[tuple[str, str, str], dict[str, str]] = {}

    def answers(w: str, rep: str, o: str) -> dict[str, str]:
        key = (w, rep, o)
        if key not in answers_cache:
            answers_cache[key] = policy_answers(by_id[w], rep, o)
        return answers_cache[key]

    enc_cache: dict[tuple[str, str], set[int]] = {}

    def token_set(tid: str, text: str) -> set[int]:
        key = (tid, text)
        if key not in enc_cache:
            enc_cache[key] = set(tokenizers[tid].encode(text, add_special_tokens=False))
        return enc_cache[key]

    def demo_texts_of(bank: Bank, rep: str) -> list[str]:
        return [render_demo(by_id[dw], rep, do, r, i + 1) for i, (dw, do, r) in enumerate(bank)]

    pools: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for w in worlds:
        for o in ORDERS:
            pools[w["split"]].append((w["world_id"], o))

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for w in worlds:
        wid, split = w["world_id"], w["split"]
        wording = R1.use_world(w)  # every row and demo rendered for this world shares its wording
        order = ORDERS[w["split_index"] % 2]
        test_strings = set(w["candidate_answers"].values())
        pool = [(dw, do) for dw, do in pools[split]
                if dw != wid and not test_strings & set(by_id[dw]["candidate_answers"].values())]
        for rep_index, rep in enumerate(REPRESENTATIONS):
            position = POSITIONS[(w["split_index"] + rep_index) % 3]  # symbolic (index 2) gets its own position
            test_ans = answers(wid, rep, order)
            record_text = "\n".join(record_lines(w, rep, order))
            ans_of = lambda a, b, rep=rep: answers(a, rep, b)  # noqa: E731

            def surface_proxy(bank: Bank, rep=rep, record_text=record_text) -> float:
                ref = set(proxy_tok.encode(record_text, add_special_tokens=False))
                return max(jaccard(set(proxy_tok.encode(d, add_special_tokens=False)), ref)
                           for d in demo_texts_of(bank, rep))

            conditions: list[tuple[str, int, float | None, Bank | None, list[str] | None]] = [
                ("zero_shot", 0, None, [], [])
            ]
            for k in SHOTS:
                cons = select_level_banks(
                    sample_banks(row_rng(wid, rep, "consistent", k), pool, k, "consistent", ans_of),
                    test_ans, "queried_belief", ans_of, surface_proxy)
                if 1.0 not in cons:
                    errors.append(f"{wid}/{rep}/k{k}: C_sep=1 consistent bank not reachable")
                    continue
                for level, bank in cons.items():
                    conditions.append(("consistent", k, level, bank, None))
                conf = select_level_banks(
                    sample_banks(row_rng(wid, rep, "conflicting", k), pool, k, "conflicting", ans_of),
                    test_ans, "reality", ans_of, surface_proxy)
                levels = sorted(conf)
                if levels:
                    level = levels[(w["split_index"] + k) % len(levels)]
                    conditions.append(("conflicting", k, level, conf[level], None))
                reference = cons[1.0]
                ref_chars = sum(len(t) for t in demo_texts_of(reference, rep))
                shuffled = sample_banks(row_rng(wid, rep, "relation_shuffled", k), pool, k, "relation_shuffled", ans_of)
                if shuffled:
                    ref_vec = token_vector(tokenizers, "\n\n".join(demo_texts_of(reference, rep)))
                    shortlist = sorted(shuffled, key=lambda b: abs(sum(len(t) for t in demo_texts_of(b, rep)) - ref_chars))[:40]
                    dev_of = lambda b: max_rel_dev(  # noqa: E731
                        token_vector(tokenizers, "\n\n".join(demo_texts_of(b, rep))), ref_vec)
                    chosen = min(shortlist, key=dev_of)
                    if dev_of(chosen) > SHUFFLED_TOKEN_TOLERANCE / 2:
                        chosen = min(shuffled, key=dev_of)
                    if dev_of(chosen) > SHUFFLED_TOKEN_TOLERANCE:
                        # Deterministic extended search when the first draw has no budget-matched bank.
                        extra = sample_banks(row_rng(wid, rep, "relation_shuffled_extended", k), pool, k,
                                             "relation_shuffled", ans_of, tries=SEARCH_TRIES * 20)
                        extra.sort(key=lambda b: abs(sum(len(t) for t in demo_texts_of(b, rep)) - ref_chars))
                        chosen = min([chosen, *extra[:400]], key=dev_of)
                    conditions.append(("relation_shuffled", k, None, chosen, None))
                fillers, metas = [], []
                for text in demo_texts_of(reference, rep):
                    f, m = matched_filler(tokenizers, text)
                    fillers.append(f)
                    metas.append(m)
                conditions.append(("irrelevant", k, None, [], fillers))
                irrelevant_meta_by_k[(wid, rep, k)] = metas
            for kind, k, target, bank, fixed_texts in conditions:
                pi_ref = "reality" if kind == "conflicting" else "queried_belief"
                demos = bank or []
                demo_texts = fixed_texts if fixed_texts is not None else demo_texts_of(demos, rep)
                value: float | None
                if kind in {"zero_shot", "irrelevant"}:
                    value = 0.0
                elif kind == "relation_shuffled":
                    value = None
                else:
                    value = target
                prompt = render_prompt(w, rep, order, position, demo_texts)
                pairs = [(answers(dw, rep, do), r) for dw, do, r in demos]
                kappa = {p: consistent(p, pairs) for p in POLICIES} if demos else {}
                detail = c_sep(test_ans, pairs, pi_ref)[1] if kind in {"consistent", "conflicting"} else {}
                tok_meta: dict[str, Any] = {}
                for tid in tok_ids:
                    tok = tokenizers[tid]
                    try:
                        lengths = {
                            r: len(joint_suffix_ids(tok, prompt, w["candidate_answers"][r], newline=True))
                            for r in CANDIDATE_ROLES
                        }
                        boundary_ok = len(set(lengths.values())) == 1
                    except Exception as exc:  # noqa: BLE001 - recorded as audit failure
                        lengths, boundary_ok = {}, False
                        errors.append(f"{wid}/{rep}/{kind}/{k}/{tid}: {exc}")
                    surface = max(
                        (jaccard(token_set(tid, d), token_set(tid, record_text)) for d in demo_texts),
                        default=0.0,
                    )
                    tok_meta[tid] = {
                        "prompt_token_count": len(tok.encode(prompt, add_special_tokens=False)),
                        "candidate_plus_newline_token_counts": lengths,
                        "joint_boundary_equal_length": boundary_ok,
                        "surface_similarity": round(surface, 6),
                    }
                rows.append({
                    "row_id": f"{wid}__{rep}__{kind}__k{k}" + ("" if target is None else f"__c{target:g}"),
                    "world_id": wid,
                    "split": split,
                    "topology": w["topology"],
                    "representation": rep,
                    **({"r1_wording_variants": wording} if R1.configured() else {}),
                    "record_order": order,
                    "position": position,
                    "bank_type": kind,
                    "k": k,
                    "pi_ref": pi_ref if kind in {"consistent", "conflicting"} else None,
                    "c_sep": value,
                    "c_sep_detail": detail,
                    "kappa": kappa,
                    "demonstrations": [
                        {"world_id": dw, "record_order": do, "displayed_role": r,
                         "topology": by_id[dw]["topology"]} for dw, do, r in demos
                    ],
                    "diversity": len({by_id[dw]["topology"] for dw, _, _ in demos}),
                    "test_policy_answers": test_ans,
                    "target_role": test_ans[pi_ref] if kind in {"consistent", "conflicting"} else None,
                    "candidate_answers": w["candidate_answers"],
                    "irrelevant_token_match": irrelevant_meta_by_k.get((wid, rep, k), []) if kind == "irrelevant" else [],
                    "prompt": prompt,
                    "prompt_sha256": digest_text(prompt),
                    "tokenization": tok_meta,
                    "scoring_authorized": False,
                    "claim_eligible": False,
                })
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "experiment_a_banks.jsonl", rows)
    audit = audit_rows(rows, by_id, tok_ids)
    audit["construction_errors"] = errors
    audit["inputs"] = {
        "world_split_manifest": {"path": rel(repo, corpus_dir / "world_split_manifest.jsonl"),
                                 "sha256": sha256(corpus_dir / "world_split_manifest.jsonl")},
        "field_label_map": ({"path": rel(repo, corpus_dir / "field_label_map.json"),
                             "sha256": sha256(corpus_dir / "field_label_map.json")} if label_map else None),
        "contract": "acl2027_workspace/behavioral_mainline_contract_20261122.json",
        "tokenizers": tok_ids,
        "builder": "scripts/build_acl2027_behavioral_mainline_banks.py",
        "builder_sha256": sha256(Path(__file__).resolve()),
    }
    audit["outputs"] = {"experiment_a_banks.jsonl": sha256(output_dir / "experiment_a_banks.jsonl"),
                        "row_count": len(rows)}
    audit["status"] = "PASS" if audit["all_checks_pass"] and not errors else "FAIL"
    (output_dir / "renderer_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def rel(repo: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo))
    except ValueError:
        return str(path.resolve())


# ---------------------------------------------------------------- audit


def audit_rows(rows: Sequence[Mapping[str, Any]], by_id: Mapping[str, Mapping[str, Any]], tok_ids: Sequence[str]) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, failures: list[str], **extra: Any) -> None:
        checks[name] = {"pass": not failures, "failure_count": len(failures), "examples": failures[:5], **extra}

    f: list[str] = []
    for r in rows:
        w = by_id[r["world_id"]]
        if r["candidate_answers"] != w["candidate_answers"]:
            f.append(r["row_id"])
        for role, s in r["candidate_answers"].items():
            if s not in r["prompt"]:
                f.append(f"{r['row_id']}: {role} missing")
    check("candidate_bytes_identical_and_present", f)

    f = []
    for r in rows:
        for d in r["demonstrations"]:
            dw = by_id[d["world_id"]]
            if d["world_id"] == r["world_id"] or dw["split"] != r["split"]:
                f.append(f"{r['row_id']}: demo {d['world_id']}")
        test_strings = set(r["candidate_answers"].values())
        for d in r["demonstrations"]:
            if test_strings & set(by_id[d["world_id"]]["candidate_answers"].values()):
                f.append(f"{r['row_id']}: test candidate reused in demo {d['world_id']}")
    check("split_and_world_disjoint_demonstrations", f)

    f = []
    for w in by_id.values():
        vals = list(w["candidate_answers"].values())
        for a in vals:
            for b in vals:
                if a != b and a in b:
                    f.append(f"{w['world_id']}: {a!r} in {b!r}")
    check("candidate_strings_not_substrings", f)

    f = [r["row_id"] for r in rows if not r["prompt"].endswith(query_suffix(by_id[r["world_id"]]))]
    check("query_last", f)

    hashes = Counter(r["prompt_sha256"] for r in rows)
    check("prompt_hashes_unique", [h for h, n in hashes.items() if n > 1])

    f = [f"{r['row_id']}/{t}" for r in rows for t in tok_ids if not r["tokenization"][t]["joint_boundary_equal_length"]]
    check("joint_boundary_equal_candidate_lengths", f)

    f = []
    for r in rows:
        if r["bank_type"] in {"consistent", "conflicting"} and not r["kappa"][r["pi_ref"]]:
            f.append(r["row_id"])
        if r["bank_type"] == "relation_shuffled" and any(r["kappa"].values()):
            f.append(r["row_id"])
    check("kappa_bank_definitions", f)

    f = []
    for r in rows:
        for m in r["irrelevant_token_match"]:
            if m["match_mode"] == "nearest" and m["max_relative_deviation"] > SHUFFLED_TOKEN_TOLERANCE:
                f.append(f"{r['row_id']}: {m['max_relative_deviation']}")
    modes = Counter(m["match_mode"] for r in rows for m in r["irrelevant_token_match"])
    check("irrelevant_filler_token_match", f, tolerance=SHUFFLED_TOKEN_TOLERANCE, match_modes=dict(modes))

    ref = {(r["world_id"], r["representation"], r["k"]): r for r in rows
           if r["bank_type"] == "consistent" and r["c_sep"] == 1.0}
    f, irr_dev = [], []
    for r in rows:
        if r["bank_type"] in {"relation_shuffled", "irrelevant"}:
            base = ref[(r["world_id"], r["representation"], r["k"])]
            for t in tok_ids:
                a, b = r["tokenization"][t]["prompt_token_count"], base["tokenization"][t]["prompt_token_count"]
                dev = abs(a - b) / b
                if r["bank_type"] == "irrelevant":
                    irr_dev.append(dev)
                if dev > SHUFFLED_TOKEN_TOLERANCE:
                    f.append(f"{r['row_id']}/{t}: {a} vs {b}")
    check("control_token_budget_within_tolerance", f, tolerance=SHUFFLED_TOKEN_TOLERANCE,
          irrelevant_max_relative_deviation=round(max(irr_dev, default=0.0), 6))

    defined = [r for r in rows if r["c_sep"] is not None]
    designed = [r for r in defined if r["bank_type"] in {"consistent", "conflicting"}]
    corr: dict[str, Any] = {}
    f = []
    for label, subset in (("consistent_and_conflicting", designed), ("descriptive_all_defined_rows", defined)):
        for split in ("discovery", "validation", "locked_test", "all"):
            rs = [r for r in subset if split == "all" or r["split"] == split]
            entry = {"n": len(rs), "r_k": pearson([r["k"] for r in rs], [r["c_sep"] for r in rs])}
            for t in tok_ids:
                entry[f"r_surface_{t}"] = pearson([r["tokenization"][t]["surface_similarity"] for r in rs],
                                                   [r["c_sep"] for r in rs])
            corr[f"{label}/{split}"] = entry
            for key, value in entry.items():
                if (label == "consistent_and_conflicting" and key.startswith("r_")
                        and value is not None and abs(value) > DECORRELATION_LIMIT):
                    f.append(f"{label}/{split}/{key}={value:.3f}")
    check("c_sep_decorrelation", f, limit=DECORRELATION_LIMIT, correlations=corr,
          gated_subset="consistent_and_conflicting",
          note="Rows without source-answer demonstrations (0-shot, irrelevant) have C_sep=0 by definition and "
               "near-zero overlap by construction; their correlations are descriptive only.")

    achieved: dict[str, Any] = {}
    for r in designed:
        key = f"{r['bank_type']}/k{r['k']}/{r['topology']}"
        achieved.setdefault(key, []).append(r["c_sep"])
    achieved_summary = {key: dict(sorted(Counter(v).items())) for key, v in sorted(achieved.items())}
    excluded = sum(1 for r in rows if r["bank_type"] in {"consistent", "conflicting"} and r["c_sep"] is None)
    return {
        "build_id": BUILD_ID,
        "scope": "tokenizer_only_no_model_weights_no_inference",
        "row_count": len(rows),
        "rows_by_split_and_bank": {f"{a}/{b}": n for (a, b), n in sorted(Counter((r["split"], r["bank_type"]) for r in rows).items())},
        "excluded_empty_rival_set": excluded,
        "c_sep_levels_by_bank_k_topology": achieved_summary,
        "checks": checks,
        "all_checks_pass": all(c["pass"] for c in checks.values()),
        "scoring_authorized": False,
        "claim_eligible": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--panel", type=Path,
                        default=Path("results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("runs/acl2027_fresh_controlled_corpus_draft_20261120"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--r1-approval", type=Path,
                        help="approval.json from build_acl2027_r1_annotation_packet.py score; builds an R1 wording bank")
    args = parser.parse_args()
    repo = args.repo.resolve()
    resolve = lambda p: p if p.is_absolute() else repo / p  # noqa: E731
    if args.r1_approval and args.output_dir == DEFAULT_OUTPUT_DIR:
        raise SystemExit("R1 banks need their own --output-dir; refusing to overwrite the production bank")
    audit = build(repo, resolve(args.output_dir), resolve(args.panel), resolve(args.corpus_dir),
                  r1_approval=resolve(args.r1_approval) if args.r1_approval else None)
    summary = {k: audit[k] for k in ("status", "row_count", "excluded_empty_rival_set", "all_checks_pass")}
    summary["failed_checks"] = [k for k, v in audit["checks"].items() if not v["pass"]]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
