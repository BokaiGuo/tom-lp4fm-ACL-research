#!/usr/bin/env python3
"""Build Experiment B (binary-to-ternary source-relation composition) banks and run the renderer audit.

Tokenizer-only preprocessing on the fresh 360-world controlled corpus.  No model
weights are loaded and no inference is run.  Definitions follow
``experiment_B_scale_convention`` in
``acl2027_workspace/behavioral_mainline_contract_20261122.json``.

Design per (test world, source order, representation):

* a total source order x > y > z over {queried_belief, reality, other_agent};
* pair-A demonstrations show x beating y, pair-B demonstrations show y beating z
  (two demonstrations each, binary records containing only the two sources plus
  the neutral storage distractor);
* demonstration slots use the fixed layout B, A, A, B, so the first and last
  demonstrations show y and only the middle ones show the composition target x;
  this keeps the first/last-demonstration heuristics from coinciding with g;
* the position of g in the ternary test record is ``(split_index + order + 2*rep) % 4``,
  so for each (world, order) one representation places g at an interior position;
* cells ``0``, ``A``, ``B``, ``AB`` share block positions: an absent pair is
  replaced in place by token-matched irrelevant filler, so all four cells have
  the same context budget;
* ``explicit_rule`` states the composed order in words with filler for every
  demonstration slot;
* ``heldout_binary_A`` / ``heldout_binary_B`` keep the ``AB`` context and test a
  new binary record of each demonstrated pair;
* compact_symbolic (Experiment C held-out family) reuses the prose g-position
  rule, so its discriminating subset matches prose world by world;
* R3 grid: pair-A and pair-B shot levels 0/1/2 crossed (3 x 3) on the same
  ternary record. ``zero``, ``A``, ``B``, ``AB`` are the (0,0), (2,0), (0,2),
  (2,2) corners; the five ``grid_a{i}_b{j}`` cells fill the rest. At level 1 the
  later slot of that pair is filler, so the B,A,A,B layout is kept.

The composition target on ternary records is g = x, the top of the transitive
closure of the demonstrated relations.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from scripts.build_acl2027_behavioral_mainline_banks import (
        CANDIDATE_ROLES,
        REPRESENTATIONS,
        SHUFFLED_TOKEN_TOLERANCE,
        TASK_LINE,
        R1,
        task_line,
        configure_r1,
        query_suffix,
        digest_text,
        joint_suffix_ids,
        load_field_label_map,
        load_panel_tokenizers,
        matched_filler,
        max_rel_dev,
        read_jsonl,
        rel,
        relabel_table,
        row_rng,
        sha256,
        token_vector,
        write_jsonl,
    )
except ModuleNotFoundError:  # Direct execution from scripts/.
    from build_acl2027_behavioral_mainline_banks import (  # type: ignore[no-redef]
        CANDIDATE_ROLES,
        REPRESENTATIONS,
        SHUFFLED_TOKEN_TOLERANCE,
        TASK_LINE,
        R1,
        task_line,
        configure_r1,
        query_suffix,
        digest_text,
        joint_suffix_ids,
        load_field_label_map,
        load_panel_tokenizers,
        matched_filler,
        max_rel_dev,
        read_jsonl,
        rel,
        relabel_table,
        row_rng,
        sha256,
        token_vector,
        write_jsonl,
    )

BUILD_ID = "acl2027_behavioral_mainline_experiment_b_20261122"
SOURCES = ("queried_belief", "reality", "other_agent")
DISTRACTOR = "object_distractor"
SOURCE_ORDERS = tuple(itertools.permutations(SOURCES))  # 6 total orders x > y > z
DEMOS_PER_PAIR = 2
DEMO_LAYOUT = ("B", "A", "A", "B")
RIVALS = ("queried_belief_prior", "first_mentioned", "last_mentioned", "majority_mention",
          "first_demo_source", "last_demo_source")
DEFAULT_B_OUTPUT_DIR = Path("runs/acl2027_behavioral_mainline_experiment_b_draft_20261122")
RESIDUAL_CELLS = ("zero", "A", "B", "AB")
GRID_LEVELS = {"zero": (0, 0), "A": (2, 0), "B": (0, 2), "AB": (2, 2),
               "grid_a1_b0": (1, 0), "grid_a0_b1": (0, 1), "grid_a1_b1": (1, 1),
               "grid_a1_b2": (1, 2), "grid_a2_b1": (2, 1)}
GRID_EXTENSION_CELLS = tuple(c for c in GRID_LEVELS if c.startswith("grid_"))
TERNARY_SHARED_CELLS = RESIDUAL_CELLS + GRID_EXTENSION_CELLS + ("explicit_rule",)
RULE_TOKEN_TOLERANCE = 0.10
RULE_LABELS = {
    "queried_belief": "location the queried person personally observed",
    "reality": "current actual location",
    "other_agent": "location reported to the other person",
}


# ---------------------------------------------------------------- rendering


def source_line(world: Mapping[str, Any], role: str, representation: str) -> str:
    c = world["candidate_answers"]
    q, o, m, x = (world[k] for k in ("queried_agent", "other_agent", "moving_agent", "target_object"))
    v = dict(q=q, o=o, m=m, x=x, QB=c["queried_belief"], RE=c["reality"], OA=c["other_agent"], OD=c[DISTRACTOR])
    if representation == "fluent_prose":
        return R1.T({"queried_belief": "b_belief", "reality": "b_reality", "other_agent": "b_report",
                     DISTRACTOR: "b_distractor"}[role], **v)
    if representation == "typed_table":
        return {
            "queried_belief": f"initial_location | {c['queried_belief']} | {R1.T('t_observed', **v)}",
            "reality": f"current_reality | {c['reality']} | {R1.T('b_t_moved', **v)}",
            "other_agent": f"report_to_other_agent | {c['other_agent']} | {R1.T('b_t_told', **v)}",
            DISTRACTOR: f"nearby_storage | {c[DISTRACTOR]} | {R1.T('b_t_directory', **v)}",
        }[role]
    if representation == "compact_symbolic":
        # Time tags carry the prose ordering cue ("Later, ...") independent of line order.
        return {
            "queried_belief": f"t0: place(Q,X,{c['queried_belief']}); observes(Q,t0); observes(O,t0)",
            "reality": f"t1: move(M,X,{c['reality']}); not_observes(Q,t1)",
            "other_agent": f"tell(M,O,X,{c['other_agent']}); not_hears(Q)",
            DISTRACTOR: f"directory_entry(X,{c[DISTRACTOR]},NEARBY_STORAGE_ENTRY)",
        }[role]
    raise ValueError(representation)


def record(world: Mapping[str, Any], roles: Sequence[str], representation: str) -> str:
    lines = [source_line(world, r, representation) for r in roles]
    if representation == "compact_symbolic":
        q, o, m, x = (world[k] for k in ("queried_agent", "other_agent", "moving_agent", "target_object"))
        lines = [f"Q={q}; O={o}; M={m}; X={x}", *lines]
    if representation == "typed_table":
        lines = relabel_table(["field | value | source/status",
                               f"queried_agent | {world['queried_agent']} | query target",
                               f"target_object | {world['target_object']} | query target", *lines])
    return "\n".join(lines)


def question(world: Mapping[str, Any]) -> str:
    return "Question: " + R1.T("question_body", q=world["queried_agent"], x=world["target_object"])


def render_demo(world: Mapping[str, Any], roles: Sequence[str], shown: str, representation: str, ordinal: int) -> str:
    return "\n".join([f"DEMONSTRATION {ordinal}", record(world, roles, representation), question(world),
                      f"Answer: {world['candidate_answers'][shown]}"])


def rule_text(order: Sequence[str]) -> str:
    x, y, z = (RULE_LABELS[r] for r in order)
    return R1.T("rule_template", X=x, Y=y, Z=z)


def mention_rivals(world: Mapping[str, Any], roles: Sequence[str], representation: str) -> dict[str, str]:
    """Surface rivals over the rendered current record, as in Experiment A (majority ties go to last)."""
    c = world["candidate_answers"]
    text = record(world, roles, representation)
    present = [r for r in CANDIDATE_ROLES if c[r] in text]
    first = {r: text.find(c[r]) for r in present}
    last = {r: text.rfind(c[r]) for r in present}
    count = {r: text.count(c[r]) for r in present}
    top = max(count.values())
    return {
        "first_mentioned": min(present, key=lambda r: first[r]),
        "last_mentioned": max(present, key=lambda r: last[r]),
        "majority_mention": max((r for r in present if count[r] == top), key=lambda r: last[r]),
    }


def render_prompt(world: Mapping[str, Any], roles: Sequence[str], representation: str, blocks: Sequence[str]) -> str:
    return "\n\n".join([task_line(), *blocks, "CURRENT RECORD\n" + record(world, roles, representation),
                        question(world), "Answer:"])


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
    by_split: dict[str, list[str]] = defaultdict(list)
    for w in worlds:
        by_split[w["split"]].append(w["world_id"])

    filler_cache: dict[str, tuple[str, dict[str, Any]]] = {}

    def filler(text: str) -> tuple[str, dict[str, Any]]:
        if text not in filler_cache:
            filler_cache[text] = matched_filler(tokenizers, text)
        return filler_cache[text]

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for w in worlds:
        wid, split, si = w["world_id"], w["split"], int(w["split_index"])
        wording = R1.use_world(w)  # every cell, control, and demo rendered for this world shares its wording
        test_strings = set(w["candidate_answers"].values())
        pool = [d for d in by_split[split]
                if d != wid and not test_strings & set(by_id[d]["candidate_answers"].values())]
        for oi in (si % 3, si % 3 + 3):  # two orders with different top sources
            order = SOURCE_ORDERS[oi]
            x, y, z = order
            pair_a, pair_b = (x, y), (y, z)
            # closure determinacy: x>y, y>z => total order with unique top x
            closure = {(x, y), (y, z), (x, z)}
            if len(closure) != 3:
                errors.append(f"{wid}/order{oi}: underdetermined closure")
                continue
            for rep_index, rep in enumerate(REPRESENTATIONS):
                rng: random.Random = row_rng("B", wid, oi, rep)
                demo_worlds = rng.sample(pool, 2 * DEMOS_PER_PAIR)
                demos: list[dict[str, Any]] = []
                for j, dw in enumerate(demo_worlds):
                    pair = pair_a if j < DEMOS_PER_PAIR else pair_b
                    roles = [pair[0], pair[1], DISTRACTOR]
                    rng.shuffle(roles)
                    demos.append({"world_id": dw, "pair": "A" if j < DEMOS_PER_PAIR else "B",
                                  "roles_in_order": roles, "displayed_role": pair[0]})
                by_pair = {p: [d for d in demos if d["pair"] == p] for p in ("A", "B")}
                slots = [by_pair[p].pop(0) for p in DEMO_LAYOUT]
                demo_texts = [render_demo(by_id[d["world_id"]], d["roles_in_order"], d["displayed_role"], rep, i + 1)
                              for i, d in enumerate(slots)]
                fillers = [filler(t) for t in demo_texts]

                # ternary test record: rotate the position of g among the four lines
                others = [r for r in (y, z, DISTRACTOR)]
                rng.shuffle(others)
                # Held-out symbolic family mirrors prose (index 0) so its discriminating subset matches.
                g_pos = (si + oi + 2 * (0 if rep == "compact_symbolic" else rep_index)) % 4
                ternary_roles = others[:g_pos] + [x] + others[g_pos:]

                def cell_blocks(cell: str) -> tuple[list[str], list[dict[str, Any]]]:
                    levels = dict(zip("AB", GRID_LEVELS[cell]))
                    seen: Counter[str] = Counter()
                    blocks, metas = [], []
                    for slot, text, (ftext, fmeta) in zip(slots, demo_texts, fillers):
                        seen[slot["pair"]] += 1
                        keep = seen[slot["pair"]] <= levels[slot["pair"]]  # earlier slot of a pair kept first
                        if keep:
                            blocks.append(text)
                        else:
                            blocks.append(ftext)
                            metas.append(fmeta)
                    return blocks, metas

                cells: list[tuple[str, list[str], list[dict[str, Any]], list[str], str]] = []
                for cell in RESIDUAL_CELLS + GRID_EXTENSION_CELLS:
                    b, m = cell_blocks(cell)
                    cells.append((cell, b, m, ternary_roles, x))
                rule_blocks = [rule_text(order)] + [f for f, _ in fillers]
                cells.append(("explicit_rule", rule_blocks, [m for _, m in fillers], ternary_roles, x))
                ab_blocks, _ = cell_blocks("AB")
                for name, pair in (("heldout_binary_A", pair_a), ("heldout_binary_B", pair_b)):
                    roles = [pair[0], pair[1], DISTRACTOR]
                    rng.shuffle(roles)
                    cells.append((name, ab_blocks, [], roles, pair[0]))

                for cell, blocks, metas, roles, target in cells:
                    prompt = render_prompt(w, roles, rep, blocks)
                    shown_in_context = [s["displayed_role"] for s, blk in zip(slots, blocks[-len(slots):])
                                        if blk.startswith("DEMONSTRATION")]
                    rivals = {
                        "transitive_composition": x if cell not in {"heldout_binary_A", "heldout_binary_B"} else target,
                        "queried_belief_prior": "queried_belief",
                        **mention_rivals(w, roles, rep),
                        "first_demo_source": shown_in_context[0] if shown_in_context else None,
                        "last_demo_source": shown_in_context[-1] if shown_in_context else None,
                    }
                    tok_meta: dict[str, Any] = {}
                    for tid in tok_ids:
                        tok = tokenizers[tid]
                        try:
                            lengths = {r: len(joint_suffix_ids(tok, prompt, w["candidate_answers"][r], newline=True))
                                       for r in CANDIDATE_ROLES}
                            ok = len(set(lengths.values())) == 1
                        except Exception as exc:  # noqa: BLE001 - recorded as audit failure
                            lengths, ok = {}, False
                            errors.append(f"{wid}/{oi}/{rep}/{cell}/{tid}: {exc}")
                        tok_meta[tid] = {"prompt_token_count": len(tok.encode(prompt, add_special_tokens=False)),
                                         "candidate_plus_newline_token_counts": lengths,
                                         "joint_boundary_equal_length": ok}
                    rows.append({
                        "row_id": f"{wid}__o{oi}__{rep}__{cell}",
                        "world_id": wid,
                        "split": split,
                        "representation": rep,
                        "source_order": list(order),
                        "order_index": oi,
                        "pair_A": list(pair_a),
                        "pair_B": list(pair_b),
                        "cell": cell,
                        **({"r1_wording_variants": wording} if R1.configured() else {}),
                        "grid_levels": dict(zip("AB", GRID_LEVELS[cell])) if cell in GRID_LEVELS else None,
                        "test_record_type": "binary" if cell.startswith("heldout_binary") else "ternary",
                        "test_roles_in_order": roles,
                        "licensed_roles": sorted(roles),
                        "target_role_g": target,
                        "rival_predictions": rivals,
                        "g_coincides_with": sorted(k for k, v in rivals.items()
                                                   if v == target and k != "transitive_composition"),
                        "demo_layout": list(DEMO_LAYOUT),
                        "demonstrations": [{**d, "slot": i + 1, "present": blk.startswith("DEMONSTRATION")}
                                           for i, (d, blk) in enumerate(zip(slots, blocks[-len(slots):]))],
                        "filler_token_match": metas,
                        "candidate_answers": w["candidate_answers"],
                        "prompt": prompt,
                        "prompt_sha256": digest_text(prompt),
                        "tokenization": tok_meta,
                        "scoring_authorized": False,
                        "claim_eligible": False,
                    })
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "experiment_b_banks.jsonl", rows)
    audit = audit_rows(rows, by_id, tok_ids)
    audit["construction_errors"] = errors
    audit["inputs"] = {
        "world_split_manifest": {"path": rel(repo, corpus_dir / "world_split_manifest.jsonl"),
                                 "sha256": sha256(corpus_dir / "world_split_manifest.jsonl")},
        "field_label_map": ({"path": rel(repo, corpus_dir / "field_label_map.json"),
                             "sha256": sha256(corpus_dir / "field_label_map.json")} if label_map else None),
        "contract": "acl2027_workspace/behavioral_mainline_contract_20261122.json",
        "tokenizers": tok_ids,
        "builder": "scripts/build_acl2027_behavioral_mainline_experiment_b.py",
        "builder_sha256": sha256(Path(__file__).resolve()),
    }
    audit["outputs"] = {"experiment_b_banks.jsonl": sha256(output_dir / "experiment_b_banks.jsonl"),
                        "row_count": len(rows)}
    audit["status"] = "PASS" if audit["all_checks_pass"] and not errors else "FAIL"
    (output_dir / "renderer_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    return audit


# ---------------------------------------------------------------- audit


def audit_rows(rows: Sequence[Mapping[str, Any]], by_id: Mapping[str, Mapping[str, Any]],
               tok_ids: Sequence[str]) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, failures: list[str], **extra: Any) -> None:
        checks[name] = {"pass": not failures, "failure_count": len(failures), "examples": failures[:5], **extra}

    f = []
    for r in rows:
        current = r["prompt"].rsplit("CURRENT RECORD\n", 1)[1]
        for role, s in r["candidate_answers"].items():
            n = current.count(s)
            if (role in r["licensed_roles"] and n != 1) or (role not in r["licensed_roles"] and n != 0):
                f.append(f"{r['row_id']}: {role} appears {n}x in current record")
        if r["candidate_answers"] != by_id[r["world_id"]]["candidate_answers"]:
            f.append(f"{r['row_id']}: candidate bytes changed")
    check("current_record_licensed_candidates_exactly_once", f)

    f = []
    for r in rows:
        test = set(r["candidate_answers"].values())
        ids = [d["world_id"] for d in r["demonstrations"]]
        if len(set(ids)) != len(ids) or r["world_id"] in ids:
            f.append(f"{r['row_id']}: demo world reuse")
        for d in r["demonstrations"]:
            dw = by_id[d["world_id"]]
            if dw["split"] != r["split"] or test & set(dw["candidate_answers"].values()):
                f.append(f"{r['row_id']}: demo {d['world_id']} split/candidate leak")
    check("split_and_candidate_disjoint_demonstrations", f)

    f = [r["row_id"] for r in rows if not r["prompt"].endswith(query_suffix(by_id[r["world_id"]]))]
    check("query_last", f)

    hashes = Counter(r["prompt_sha256"] for r in rows)
    dup = [h for h, n in hashes.items() if n > 1]
    # heldout rows legitimately differ only by test record; AB and heldout share context, never the prompt
    check("prompt_hashes_unique", dup)

    f = [f"{r['row_id']}/{t}" for r in rows for t in tok_ids if not r["tokenization"][t]["joint_boundary_equal_length"]]
    check("joint_boundary_equal_candidate_lengths", f)

    f = []
    for r in rows:
        levels = GRID_LEVELS.get(r["cell"], (2, 2) if r["cell"].startswith("heldout") else (0, 0))
        for pair, level in zip("AB", levels):
            flags = [d["present"] for d in r["demonstrations"] if d["pair"] == pair]
            if flags != [True] * level + [False] * (DEMOS_PER_PAIR - level):
                f.append(f"{r['row_id']}: pair {pair} presence {flags} != level {level}")
        for d in r["demonstrations"]:
            pair = r["pair_A"] if d["pair"] == "A" else r["pair_B"]
            if d["displayed_role"] != pair[0] or set(d["roles_in_order"]) != {pair[0], pair[1], DISTRACTOR}:
                f.append(f"{r['row_id']}: demo {d['slot']} does not show its pair winner")
        if [d["pair"] for d in r["demonstrations"]] != list(DEMO_LAYOUT):
            f.append(f"{r['row_id']}: demo layout")
        if r["test_record_type"] == "ternary" and r["target_role_g"] != r["source_order"][0]:
            f.append(f"{r['row_id']}: g is not the closure top")
    check("cell_and_relation_definitions", f)

    groups: dict[tuple, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        groups[(r["world_id"], r["order_index"], r["representation"])][r["cell"]] = r
    f, rule_dev, rule_fail = [], [], []
    for key, cells in groups.items():
        ab = cells["AB"]
        for cell in ("zero", "A", "B", *GRID_EXTENSION_CELLS, "explicit_rule"):
            for t in tok_ids:
                a = cells[cell]["tokenization"][t]["prompt_token_count"]
                b = ab["tokenization"][t]["prompt_token_count"]
                dev = abs(a - b) / b
                if cell == "explicit_rule":
                    rule_dev.append(dev)
                    if dev > RULE_TOKEN_TOLERANCE:
                        rule_fail.append(f"{key}/{t}: {a} vs {b}")
                elif dev > SHUFFLED_TOKEN_TOLERANCE:
                    f.append(f"{key}/{cell}/{t}: {a} vs {b}")
        # residual cells share demo slots and the same ternary record
        if len({tuple(cells[c]["test_roles_in_order"]) for c in TERNARY_SHARED_CELLS}) != 1:
            f.append(f"{key}: ternary record differs across residual cells")
    check("residual_cells_token_budget_matched", f, tolerance=SHUFFLED_TOKEN_TOLERANCE)
    check("explicit_rule_token_budget", rule_fail, tolerance=RULE_TOKEN_TOLERANCE,
          max_relative_deviation=round(max(rule_dev, default=0.0), 6))

    modes = Counter(m["match_mode"] for r in rows for m in r["filler_token_match"])
    f = [r["row_id"] for r in rows for m in r["filler_token_match"]
         if m["match_mode"] == "nearest" and m["max_relative_deviation"] > SHUFFLED_TOKEN_TOLERANCE]
    check("filler_token_match", f, match_modes=dict(modes))

    ternary_ab = [r for r in rows if r["cell"] == "AB"]
    coincidence = Counter(k for r in ternary_ab for k in r["g_coincides_with"])
    g_position = Counter(r["test_roles_in_order"].index(r["target_role_g"]) for r in ternary_ab)
    disc_rows = [r for r in ternary_ab if not r["g_coincides_with"]]
    discriminating = len(disc_rows)
    disc_by = Counter((r["split"], r["representation"]) for r in disc_rows)
    splits = sorted({r["split"] for r in rows})
    f = [f"{s}/{rep}" for s in splits for rep in REPRESENTATIONS if disc_by[(s, rep)] == 0]
    f += [f"{r['row_id']}: rival missing" for r in rows if set(RIVALS) - set(r["rival_predictions"])]
    check("discriminating_rows_every_split_and_representation", f,
          counts={f"{s}/{rep}": disc_by[(s, rep)] for s in splits for rep in REPRESENTATIONS})
    balance = {
        "source_orders": dict(Counter(">".join(r["source_order"]) for r in ternary_ab)),
        "g_position_in_ternary_record": {str(k): v for k, v in sorted(g_position.items())},
        "discriminating_by_g_source": dict(Counter(r["target_role_g"] for r in disc_rows)),
        "discriminating_by_g_position": {str(k): v for k, v in sorted(
            Counter(r["test_roles_in_order"].index(r["target_role_g"]) for r in disc_rows).items())},
    }
    return {
        "build_id": BUILD_ID,
        "scope": "tokenizer_only_no_model_weights_no_inference",
        "row_count": len(rows),
        "rows_by_split_and_cell": {f"{a}/{b}": n for (a, b), n in
                                   sorted(Counter((r["split"], r["cell"]) for r in rows).items())},
        "ternary_AB_rows": len(ternary_ab),
        "rival_coincidence_with_g_on_AB": dict(coincidence),
        "ternary_AB_rows_where_no_rival_coincides": discriminating,
        "balance": balance,
        "notes": [
            "explicit_rule has rule text plus filler for every demonstration slot; its budget is checked at a looser "
            "tolerance and reported, because the rule cannot replace a demonstration slot exactly.",
            "Experiment B renders the other-agent source as a report in every world; the corpus topology label is "
            "not used for B.",
            "Demonstrations are placed before the current record; position is not varied in B.",
            "R3 grid cells grid_a{i}_b{j} are a double-cancellation extension; they do not enter Gate B1.",
            "Fixed demo layout B,A,A,B: pair-B demos are always outermost. Recency/primacy over demonstrations "
            "therefore predicts y, never g; this is a deliberate rival, not a counterbalanced factor.",
            "Rows where g = queried_belief (2 of 6 orders) or g sits first/last in the test record always coincide "
            "with a rival; Gate B1 is evaluated on the discriminating subset, with coincident rows reported separately.",
        ],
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
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_B_OUTPUT_DIR)
    parser.add_argument("--r1-approval", type=Path,
                        help="approval.json from build_acl2027_r1_annotation_packet.py score; builds an R1 wording bank")
    args = parser.parse_args()
    repo = args.repo.resolve()
    resolve = lambda p: p if p.is_absolute() else repo / p  # noqa: E731
    if args.r1_approval and args.output_dir == DEFAULT_B_OUTPUT_DIR:
        raise SystemExit("R1 banks need their own --output-dir; refusing to overwrite the production bank")
    audit = build(repo, resolve(args.output_dir), resolve(args.panel), resolve(args.corpus_dir),
                  r1_approval=resolve(args.r1_approval) if args.r1_approval else None)
    summary = {k: audit[k] for k in ("status", "row_count", "ternary_AB_rows",
                                     "ternary_AB_rows_where_no_rival_coincides", "all_checks_pass")}
    summary["failed_checks"] = [k for k, v in audit["checks"].items() if not v["pass"]]
    summary["construction_error_count"] = len(audit["construction_errors"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
